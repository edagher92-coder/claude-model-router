import test from 'node:test';
import assert from 'node:assert/strict';
import {route, policy} from './router.mjs';

const now = 1_800_000_000_000;
function fixture(role='sol') {
  const packet = {runId:'fixture_run', scope:'fixture_scope', role, risk:'low',
    dataClass:'public', authorized:true, independent:true, verifiable:true,
    attempt:0, estimatedTokens:500, estimatedSeconds:10,
    budget:{remainingTokens:2000, remainingSeconds:60}};
  const models=[...new Set(Object.values(policy.models).flat())];
  const host={now, accountId:'fixture_account', scope:packet.scope, surface:'codex', allowedModels:models,
    availableSlots:4, activeHelpers:0,
    capabilities:models.map(model=>({model, accountId:'fixture_account', surface:'codex', scope:packet.scope,
      available:true, observedAt:now, dataClasses:['public'],
      reasoningEfforts:['low','medium','high','xhigh','max','ultra']})),
    allowance:{accountId:'fixture_account', relevantWindows:['short','weekly'],
      observations:['short','weekly'].map(windowId=>({accountId:'fixture_account',
        windowId, usedPercent:10, observedAt:now}))}};
  return {packet,host};
}
function selected(packet,host,effort) {
  const actual=route(packet,host);
  assert.equal(actual.status,'eligible');
  assert.equal(actual.reasoningEffort,effort);
  assert.equal(typeof actual.reasoningReason,'string');
  assert.ok(actual.reasoningReason.length>0);
  assert.equal(actual.execution,'not_invoked');
  return actual;
}

test('missing reasoning preserves the exact old API return shape with old capabilities',()=>{
  const {packet,host}=fixture();
  host.capabilities.forEach(cap=>{delete cap.reasoningEfforts;});
  assert.deepEqual(route(packet,host),{status:'eligible',reason:'verified_capability',
    role:'sol',model:'gpt-6.2-sol',mode:'quality',fallback:false,maxHelpers:3,
    execution:'not_invoked'});
});

test('known complexity chooses low, medium, and high on verified capabilities',()=>{
  for(const [complexity,effort] of [['routine','low'],['standard','medium'],['complex','high']]) {
    const {packet,host}=fixture(); packet.reasoning={complexity};
    selected(packet,host,effort);
  }
});

test('selects the smallest suitable supported effort independent of catalog order',()=>{
  for(const [complexity,supported,expected,maxEffort] of [
    ['routine',['ultra','high','medium'],'medium'],
    ['standard',['max','high','low'],'high'],
    ['complex',['ultra','max','xhigh','medium'],'xhigh','xhigh'],
  ]) {
    const {packet,host}=fixture(); packet.reasoning={complexity};
    if(maxEffort) packet.reasoning.maxEffort=maxEffort;
    host.capabilities.forEach(cap=>{cap.reasoningEfforts=supported;});
    selected(packet,host,expected);
  }
});

test('omitting the ceiling holds when the only suitable supported effort exceeds high',()=>{
  const {packet,host}=fixture(); packet.reasoning={complexity:'complex'};
  host.capabilities.forEach(cap=>{cap.reasoningEfforts=['ultra','max','xhigh','medium'];});
  assert.equal(route(packet,host).status,'hold');
});

test('verified Sol failure raises the target one level, capped at high',()=>{
  for(const [complexity,expected] of [['routine','medium'],['standard','high'],['complex','high']]) {
    const {packet,host}=fixture(); packet.reasoning={complexity};
    packet.attempt=1; packet.priorFailure='verification';
    selected(packet,host,expected);
  }
});

test('an independent fresh packet resets effort after a failed packet',()=>{
  const {packet,host}=fixture(); packet.reasoning={complexity:'routine'};
  const retry={...packet,attempt:1,priorFailure:'verification'};
  selected(retry,host,'medium');
  selected({...packet,runId:'fresh_fixture_run'},host,'low');
  assert.equal(packet.attempt,0);
  assert.equal(Object.hasOwn(packet,'priorFailure'),false);
});

test('helper verification failures retain keep_on_sol semantics',()=>{
  for(const role of ['terra','luna']) {
    const {packet,host}=fixture(role);
    packet.reasoning={complexity:'routine'}; packet.attempt=1; packet.priorFailure='verification';
    assert.deepEqual(route(packet,host),{status:'keep_on_sol',reason:'helper_failed_escalate'});
  }
});

test('a capability-restricted helper can use its legitimate supported Sol fallback',()=>{
  const {packet,host}=fixture('terra'); packet.reasoning={complexity:'standard'};
  host.capabilities.find(cap=>cap.model==='gpt-6.1-terra').reasoningEfforts=['low'];
  const actual=selected(packet,host,'medium');
  assert.equal(actual.model,'gpt-6.2-sol');
  assert.equal(actual.fallback,true);
});

test('known but insufficient efforts hold the lead and leave Astra waiting',()=>{
  for(const [role,status] of [['sol','hold'],['astra','waiting_review']]) {
    const {packet,host}=fixture(role); packet.reasoning={complexity:'complex'};
    host.capabilities.forEach(cap=>{cap.reasoningEfforts=['low','medium'];});
    assert.equal(route(packet,host).status,status);
  }
});

test('old API helper fallback remains compatible without reasoning metadata',()=>{
  const {packet,host}=fixture('terra');
  host.capabilities.forEach(cap=>{delete cap.reasoningEfforts;});
  host.capabilities.find(cap=>cap.model==='gpt-6.1-terra').available=false;
  assert.deepEqual(route(packet,host),{status:'eligible',reason:'verified_capability',
    role:'terra',model:'gpt-6.2-sol',mode:'quality',fallback:true,maxHelpers:3,
    execution:'not_invoked'});
});
