import assert from 'node:assert/strict';
import test from 'node:test';
import {auditProjection, policy, route} from './router.mjs';

const now = 1_800_000_000_000;
const efforts = ['low', 'medium', 'high', 'xhigh', 'max', 'ultra'];

function context(role = 'sol') {
  const packet = {
    runId: 'run_1',
    scope: 'project_1',
    role,
    risk: 'low',
    dataClass: 'private',
    authorized: true,
    attempt: 0,
    estimatedTokens: 500,
    estimatedSeconds: 10,
    budget: {remainingTokens: 2000, remainingSeconds: 60},
    independent: true,
    verifiable: true,
    reasoning: {complexity: 'routine'},
  };
  const models = [...new Set(Object.values(policy.models).flat())];
  const host = {
    now,
    accountId: 'account_1',
    scope: packet.scope,
    surface: 'codex',
    allowedModels: models,
    availableSlots: 4,
    activeHelpers: 0,
    capabilities: models.map(model => ({
      model,
      accountId: 'account_1',
      surface: 'codex',
      scope: packet.scope,
      available: true,
      observedAt: now,
      dataClasses: ['public', 'private'],
      reasoningEfforts: [...efforts],
    })),
    allowance: {
      accountId: 'account_1',
      relevantWindows: ['short', 'weekly'],
      observations: [
        {accountId: 'account_1', windowId: 'short', usedPercent: 10, observedAt: now},
        {accountId: 'account_1', windowId: 'weekly', usedPercent: 20, observedAt: now},
      ],
    },
  };
  const capability = host.capabilities.find(row => row.model === policy.models[role][0]);
  return {packet, host, capability};
}

function assertBlocked(decision, status, reason) {
  assert.equal(decision.status, status);
  assert.equal(decision.reason, reason);
  assert.equal(decision.model, undefined);
  assert.equal(decision.reasoningEffort, undefined);
}

test('Astra review has a high effort floor, even under allowance conservation', () => {
  const {packet, host} = context('astra');
  host.allowance.observations[1].usedPercent = 86;
  const decision = route(packet, host);
  assert.equal(decision.status, 'eligible');
  assert.equal(decision.model, 'gpt-6.2-astra');
  assert.equal(decision.mode, 'efficiency');
  assert.equal(decision.reasoningEffort, 'high');
  assert.equal(decision.execution, 'not_invoked');
});

test('Astra waits when its verified model cannot meet the review effort floor', () => {
  const {packet, host, capability} = context('astra');
  for (const availableEfforts of [['low', 'medium'], ['xhigh', 'max', 'ultra']]) {
    capability.reasoningEfforts = availableEfforts;
    assertBlocked(route(packet, host), 'waiting_review', 'required_reasoning_unavailable');
  }
  host.capabilities = host.capabilities.filter(row => row !== capability);
  assertBlocked(route(packet, host), 'waiting_review', 'required_model_unavailable');
});

test('Astra waits when an explicit effort cap falls below the review floor', () => {
  for (const maxEffort of ['low', 'medium']) {
    const {packet, host} = context('astra');
    packet.reasoning.maxEffort = maxEffort;
    assertBlocked(route(packet, host), 'waiting_review', 'required_reasoning_unavailable');
  }
});

test('material and high risk retain their effort floors under allowance conservation', () => {
  for (const [risk, floor, belowFloor] of [
    ['material', 'medium', 'low'],
    ['high', 'high', 'medium'],
  ]) {
    const {packet, host} = context();
    packet.risk = risk;
    host.allowance.observations[1].usedPercent = 86;
    const decision = route(packet, host);
    assert.equal(decision.status, 'eligible');
    assert.equal(decision.reasoningEffort, floor);
    packet.reasoning.maxEffort = belowFloor;
    assertBlocked(route(packet, host), 'hold', 'required_reasoning_unavailable');
  }
});

test('unknown effort capability fails closed for an otherwise verified model', () => {
  for (const reasoningEfforts of [undefined, null, [], 'high', ['unknown']]) {
    const {packet, host, capability} = context();
    capability.reasoningEfforts = reasoningEfforts;
    assertBlocked(route(packet, host), 'hold', 'required_reasoning_unavailable');
  }
});

test('effort preferences cannot bypass authorization, scope, usage or execution budgets', () => {
  for (const [reason, alter] of [
    ['permission_required', ({packet}) => { packet.authorized = false; }],
    ['scope_mismatch', ({host}) => { host.scope = 'other_project'; }],
    ['usage_unknown', ({host}) => { host.allowance.observations.pop(); }],
    ['window_exhausted', ({host}) => { host.allowance.observations[0].usedPercent = 100; }],
    ['remaining_budget', ({packet}) => { packet.budget.remainingTokens = 499; }],
  ]) {
    const input = context();
    input.packet.reasoning.maxEffort = 'low';
    alter(input);
    assertBlocked(route(input.packet, input.host), 'hold', reason);
  }
});

test('prior refusal, safety failure and indeterminate outcomes cannot trigger retries', () => {
  for (const role of ['sol', 'terra', 'astra']) {
    for (const priorFailure of ['refusal', 'safety', 'indeterminate']) {
      const {packet, host} = context(role);
      packet.attempt = 1;
      packet.priorFailure = priorFailure;
      packet.reasoning = {complexity: 'complex', maxEffort: 'high'};
      assertBlocked(route(packet, host), 'hold', 'no_automatic_retry');
    }
  }
});

test('the audit keeps valid effort recommendations separate from execution claims', () => {
  const {packet, host} = context('astra');
  const decision = route(packet, host);
  assert.equal(decision.execution, 'not_invoked');
  assert.equal(decision.reasoningEffort, 'high');
  assert.equal(decision.reasoningReason, 'review_floor');
  assert.deepEqual(auditProjection({
    ...decision,
    execution: 'invoked',
    actualModel: 'gpt-6.2-astra',
    actualReasoningEffort: 'high',
    invocationId: 'unverified_invocation',
  }), {
    schemaVersion: 1,
    role: 'astra',
    model: 'gpt-6.2-astra',
    status: 'eligible',
    reason: 'verified_capability',
    reasoningEffort: 'high',
    reasoningReason: 'review_floor',
  });
  assert.deepEqual(auditProjection({
    status: 'waiting_review',
    reason: 'required_reasoning_unavailable',
    reasoningEffort: 'private_effort_string',
    reasoningReason: 'private_reason_string',
  }), {
    schemaVersion: 1,
    status: 'waiting_review',
    reason: 'required_reasoning_unavailable',
  });
  assert.deepEqual(auditProjection({
    reasoningEffort: ['high'],
    reasoningReason: {value: decision.reasoningReason},
  }), {schemaVersion: 1});
});
