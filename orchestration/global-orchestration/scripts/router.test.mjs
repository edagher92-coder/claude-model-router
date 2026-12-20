import test from 'node:test';
import assert from 'node:assert/strict';
import {route, acceptance, auditProjection, policy} from './router.mjs';

const now = 1_800_000_000_000;
const digest = 'a'.repeat(64);
const accountId = 'account_1';
function context(role = 'sol') {
  const packet = {
    runId:'run_1', scope:'project_1', role, risk:'low', dataClass:'public',
    authorized:true, attempt:0, estimatedTokens:500, estimatedSeconds:10,
    budget:{remainingTokens:2000, remainingSeconds:60}, independent:true, verifiable:true,
  };
  const models = [...new Set(Object.values(policy.models).flat())];
  const host = {
    now, accountId, scope:packet.scope, surface:'codex', allowedModels:models,
    availableSlots:4, activeHelpers:0,
    capabilities:models.map(model => ({model, accountId, surface:'codex', scope:packet.scope,
      available:true, observedAt:now, dataClasses:['public','private']})),
    allowance:{accountId:'account_1', relevantWindows:['short','weekly'], observations:[
      {accountId:'account_1',windowId:'short',usedPercent:10,observedAt:now},
      {accountId:'account_1',windowId:'weekly',usedPercent:20,observedAt:now},
    ]},
  };
  return {packet, host};
}
function reason(packet, host, status, expected) {
  const actual = route(packet, host);
  assert.equal(actual.status, status);
  assert.equal(actual.reason, expected);
  return actual;
}
function reviewContext() {
  return {candidateDigest:digest, tests:{passed:true, candidateDigest:digest}, authorInvocationId:'author_1', now,
    review:{model:'gpt-6.2-astra', verdict:'pass', candidateDigest:digest,
      invocationId:'reviewer_1', completedAt:now}};
}

test('verified lead remains advisory and returns the precise allowed model', () => {
  const {packet,host}=context();
  assert.deepEqual(route(packet,host), {status:'eligible',reason:'verified_capability',role:'sol',
    model:'gpt-6.2-sol',mode:'quality',fallback:false,maxHelpers:3,execution:'not_invoked'});
});

test('authorization and exact task scope gate dispatch', () => {
  for(const authorized of [false,undefined,1,'true']) {
    const {packet,host}=context(); packet.authorized=authorized;
    reason(packet,host,'hold','permission_required');
  }
  const {packet,host}=context(); host.scope='another_project';
  reason(packet,host,'hold','scope_mismatch');
});

test('unsafe and indeterminate failures never trigger an automatic retry', () => {
  for(const priorFailure of ['safety','indeterminate']) {
    const {packet,host}=context('astra'); packet.priorFailure=priorFailure;
    reason(packet,host,'hold','no_automatic_retry');
  }
});

test('attempt budget is a strict dispatch boundary', () => {
  const {packet,host}=context(); packet.attempt=policy.budgets.maxAttempts-1;
  assert.equal(route(packet,host).status,'eligible');
  packet.attempt++; reason(packet,host,'hold','attempt_budget');
});

test('packet token and time ceilings allow equality and stop overruns', () => {
  for(const [key,limit] of [['estimatedTokens',policy.budgets.maxPacketTokens],['estimatedSeconds',policy.budgets.maxPacketSeconds]]) {
    const {packet,host}=context(); packet.budget={remainingTokens:1e6,remainingSeconds:1e6};
    packet[key]=limit; assert.equal(route(packet,host).status,'eligible');
    packet[key]=limit+1; reason(packet,host,'hold','packet_budget');
  }
});

test('remaining budgets are required, finite, and sufficient in both dimensions', () => {
  for(const budget of [undefined,{}, {remainingTokens:499,remainingSeconds:10},
    {remainingTokens:500,remainingSeconds:9}, {remainingTokens:Infinity,remainingSeconds:10},
    {remainingTokens:500,remainingSeconds:NaN}]) {
    const {packet,host}=context(); packet.budget=budget;
    reason(packet,host,'hold','remaining_budget');
  }
  const {packet,host}=context(); packet.budget={remainingTokens:500,remainingSeconds:10};
  assert.equal(route(packet,host).status,'eligible');
});

test('native Claude requires a verified bridge even when GPT evidence exists', () => {
  const {packet,host}=context(); host.surface='claude-native';
  reason(packet,host,'handoff','gpt_bridge_unverified');
});

test('missing, stale, wrong-account and duplicate allowance evidence hold new dispatch', () => {
  for(const mutate of [h=>{delete h.allowance;}, h=>{h.allowance.observations.pop();},
    h=>{h.allowance.observations[0].observedAt=now-300001;},
    h=>{h.allowance.observations[0].accountId='other';},
    h=>{h.allowance.observations.push({...h.allowance.observations[0]});}]) {
    const {packet,host}=context(); mutate(host); reason(packet,host,'hold','usage_unknown');
  }
});

test('binds allowance and capability evidence to the executing account', () => {
  const {packet,host}=context();
  const own = host.capabilities.find(cap => cap.model === 'gpt-6.2-sol');
  const other = {...own, accountId:'other_account'};
  host.capabilities = [other];
  reason(packet,host,'hold','required_model_unavailable');
  host.capabilities = [{...own, accountId:undefined}];
  reason(packet,host,'hold','required_model_unavailable');
  host.capabilities = [other, own];
  assert.equal(route(packet,host).model,'gpt-6.2-sol');

  host.allowance.accountId = 'other_account';
  host.allowance.observations.forEach(row => { row.accountId = 'other_account'; });
  reason(packet,host,'hold','allowance_account_mismatch');

  delete host.accountId;
  reason(packet,host,'hold','execution_account_unknown');
});

test('an exhausted relevant allowance window blocks even when others have capacity', () => {
  const {packet,host}=context(); host.allowance.observations[1].usedPercent=100;
  reason(packet,host,'hold','window_exhausted');
});

test('caller cannot extend allowance freshness beyond the policy limit', () => {
  const {packet,host}=context();
  host.allowance.maxAgeMs=policy.evidenceMaxAgeMs*10;
  host.allowance.observations.forEach(row=>{row.observedAt=now-policy.evidenceMaxAgeMs-1;});
  reason(packet,host,'hold','usage_unknown');
});

test('low allowance changes concurrency to one without silently changing models', () => {
  const {packet,host}=context('terra'); host.allowance.observations[1].usedPercent=86;
  const result=route(packet,host);
  assert.equal(result.model,'gpt-6.1-terra'); assert.equal(result.mode,'efficiency');
  assert.equal(result.maxHelpers,1);
  host.activeHelpers=1; reason(packet,host,'wait','helper_capacity');
});

test('explicit efficiency applies even with abundant allowance', () => {
  const {packet,host}=context('luna'); host.allowance.explicitMode='efficiency';
  assert.equal(route(packet,host).maxHelpers,1);
});

test('6.1 helpers are chosen by actual model identity', () => {
  for(const [role,model] of [['terra','gpt-6.1-terra'],['luna','gpt-6.1-sol']]) {
    const {packet,host}=context(role); const result=route(packet,host);
    assert.equal(result.model,model); assert.equal(result.fallback,false);
  }
});

test('helper work must be low risk, independent and verifiable', () => {
  for(const role of ['terra','luna']) for(const change of [
    {risk:'material'}, {risk:'high'}, {independent:false}, {verifiable:false},
  ]) {
    const {packet,host}=context(role); Object.assign(packet,change);
    reason(packet,host,'keep_on_sol','helper_not_suitable');
  }
});

test('helper failure escalates to the lead instead of consuming another helper attempt', () => {
  const {packet,host}=context('luna'); packet.priorFailure='tests_failed'; packet.attempt=1;
  reason(packet,host,'keep_on_sol','helper_failed_escalate');
});

test('host and helper capacities wait without claiming execution', () => {
  const {packet,host}=context('terra'); host.availableSlots=0;
  reason(packet,host,'wait','host_capacity'); host.availableSlots=1;
  host.activeHelpers=policy.budgets.maxHelpers;
  reason(packet,host,'wait','helper_capacity');
});

test('a helper can fall back only to explicitly allowlisted verified Sol', () => {
  const {packet,host}=context('terra'); host.allowedModels=['gpt-6.2-sol'];
  const result=route(packet,host); assert.equal(result.model,'gpt-6.2-sol'); assert.equal(result.fallback,true);
  host.capabilities=host.capabilities.filter(c=>c.model!=='gpt-6.2-sol');
  reason(packet,host,'hold','required_model_unavailable');
});

test('aliases, role labels and unallowlisted capabilities cannot satisfy a model requirement', () => {
  for(const model of ['astra','gpt-6.2-sol','gpt-6.1-astra']) {
    const {packet,host}=context('astra'); host.capabilities=[{...host.capabilities[0],model}];
    reason(packet,host,'waiting_review','required_model_unavailable');
  }
  const {packet,host}=context('astra'); host.allowedModels=['gpt-6.2-sol'];
  reason(packet,host,'waiting_review','required_model_unavailable');
});

test('capability evidence binds model, surface, scope, availability and privacy class', () => {
  for(const change of [{surface:'api'},{scope:'other_project'},{available:false},
    {available:'true'},{dataClasses:['public']},{dataClasses:undefined}]) {
    const {packet,host}=context(); packet.dataClass='private';
    host.capabilities=host.capabilities.filter(c=>c.model==='gpt-6.2-sol');
    Object.assign(host.capabilities[0],change);
    reason(packet,host,'hold','required_model_unavailable');
  }
});

test('API dispatch requires API evidence rather than borrowing Codex availability', () => {
  const {packet,host}=context(); host.surface='api';
  reason(packet,host,'hold','required_model_unavailable');
  host.capabilities.forEach(c=>{c.surface='api';});
  assert.equal(route(packet,host).status,'eligible');
});

test('restricted packets require explicitly attested restricted capability', () => {
  const {packet,host}=context(); packet.dataClass='restricted';
  reason(packet,host,'hold','required_model_unavailable');
  host.capabilities.find(c=>c.model==='gpt-6.2-sol').dataClasses.push('restricted');
  assert.equal(route(packet,host).status,'eligible');
});

test('capability age accepts its boundary but rejects stale, future and nonfinite timestamps', () => {
  const {packet,host}=context(); const cap=host.capabilities.find(c=>c.model==='gpt-6.2-sol');
  cap.observedAt=now-policy.evidenceMaxAgeMs; assert.equal(route(packet,host).status,'eligible');
  for(const observedAt of [now-policy.evidenceMaxAgeMs-1,now+1,NaN,Infinity,'today']) {
    cap.observedAt=observedAt; reason(packet,host,'hold','required_model_unavailable');
  }
});

test('duplicate capability attestations are ambiguous and fail closed', () => {
  const {packet,host}=context('astra');
  host.capabilities.push({...host.capabilities.find(c=>c.model==='gpt-6.2-astra')});
  reason(packet,host,'waiting_review','required_model_unavailable');
});

test('invalid routing identities, numbers and enumerations are rejected', () => {
  for(const change of [{runId:'private content / path'},{scope:''},{role:'reviewer'},
    {risk:'critical'},{dataClass:'secret'},{attempt:-1},{attempt:0.5},
    {estimatedTokens:NaN},{estimatedSeconds:Infinity}]) {
    const {packet,host}=context(); Object.assign(packet,change);
    assert.throws(()=>route(packet,host),TypeError);
  }
  for(const change of [{now:NaN},{availableSlots:-1},{availableSlots:0.5},
    {surface:'unknown'},{capabilities:null},{allowedModels:null}]) {
    const {packet,host}=context(); Object.assign(host,change);
    assert.throws(()=>route(packet,host),TypeError);
  }
});

test('acceptance requires passing tests independently of review', () => {
  for(const tests of [false,undefined,'true', {passed:true},
    {passed:true,candidateDigest:[digest]}, {passed:false,candidateDigest:digest}]) {
    const input=reviewContext(); input.tests=tests;
    assert.equal(acceptance(input).reason,'tests_required');
  }
  const {tests, ...legacy} = reviewContext();
  assert.equal(acceptance({...legacy, testsPassed:tests.passed}).reason,'tests_required');
});

test('passing tests from another candidate cannot satisfy an exact Astra review', () => {
  const input=reviewContext();
  input.tests.candidateDigest='b'.repeat(64);
  assert.deepEqual(acceptance(input),{status:'waiting',reason:'tests_candidate_mismatch'});
});

test('acceptance fails closed on absent, mismatched or nonindependent Astra review', () => {
  for(const change of [null,{model:'gpt-6.2-sol'},{verdict:'fail'},
    {candidateDigest:'b'.repeat(64)},{invocationId:'author_1'},{invocationId:''},
    {completedAt:now+1},{completedAt:NaN}]) {
    const input=reviewContext(); input.review=change===null?null:{...input.review,...change};
    assert.deepEqual(acceptance(input),{status:'waiting',reason:'independent_astra_required'});
  }
});

test('a matching independent Astra receipt accepts only the tested candidate and never deploys', () => {
  assert.deepEqual(acceptance(reviewContext()),{status:'accepted',reason:'matching_tests_and_astra',deploymentAuthorized:false});
  const changed=reviewContext(); changed.candidateDigest='c'.repeat(64);
  assert.equal(acceptance(changed).status,'waiting');
});

test('acceptance rejects malformed candidate identifiers and clock input', () => {
  for(const change of [{candidateDigest:'a'.repeat(63)},{candidateDigest:'A'.repeat(64)},{candidateDigest:[digest]},
    {authorInvocationId:'token with spaces'},{now:NaN}]) {
    assert.throws(()=>acceptance({...reviewContext(),...change}),TypeError);
  }
});

test('audit projection preserves only approved metadata and never arbitrary payloads or secrets', () => {
  const event={runId:'run_1',packetId:'packet_1',role:'astra',model:'gpt-6.2-astra',
    candidateDigest:digest,status:'accepted',reason:'matching_tests_and_astra',
    inputTokens:100,outputTokens:50,elapsedMs:12,cost:0,
    prompt:'CONFIDENTIAL_PROMPT',response:'CONFIDENTIAL_RESPONSE',apiKey:'SECRET_KEY',
    authorization:'Bearer SECRET',scope:'PRIVATE_PROJECT',accountId:'SECRET_ACCOUNT',review:{private:'SECRET'},
    capabilities:[{secret:'SECRET'}]};
  assert.deepEqual(auditProjection(event),{schemaVersion:1,runId:'run_1',packetId:'packet_1',
    role:'astra',model:'gpt-6.2-astra',candidateDigest:digest,status:'accepted',
    reason:'matching_tests_and_astra',inputTokens:100,outputTokens:50,elapsedMs:12,cost:0});
  assert.doesNotMatch(JSON.stringify(auditProjection(event)),/CONFIDENTIAL|SECRET|PRIVATE/);
});

test('audit projection drops malformed identifiers, unapproved labels and invalid metrics', () => {
  assert.deepEqual(auditProjection({runId:'private email@example.com',packetId:'x'.repeat(81),
    role:'secret role',model:'unknown',candidateDigest:'not a digest',status:'RAW_PRIVATE_TEXT',
    reason:'RAW_PRIVATE_REASON',inputTokens:-1,outputTokens:Infinity,elapsedMs:NaN,cost:'10'}),{schemaVersion:1});
});

test('routing and audit projection leave supplied evidence unchanged', () => {
  const input=context('terra'); const before=structuredClone(input);
  route(input.packet,input.host); auditProjection(input.packet);
  assert.deepEqual(input,before);
});
