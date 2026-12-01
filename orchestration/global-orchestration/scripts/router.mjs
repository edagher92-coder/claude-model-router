import {readFileSync} from 'node:fs';
import {evaluateAllowance} from './allowance.mjs';
export const policy = JSON.parse(readFileSync(new URL('../policy.json', import.meta.url), 'utf8'));
const roles = Object.keys(policy.models);
const hash = /^[a-f0-9]{64}$/;
const opaque = /^[a-zA-Z0-9_-]{1,80}$/;
const isDigest = value => typeof value === 'string' && hash.test(value);
const isOpaqueId = value => typeof value === 'string' && opaque.test(value);
const finite = x => typeof x === 'number' && Number.isFinite(x) && x >= 0;
const result = (status, reason, extra={}) => ({status, reason, ...extra});
const effortPolicy = policy.reasoning;
const effortRank = effort => effortPolicy.levels.indexOf(effort);
const reasoningReasons = ['task_complexity', 'risk_floor', 'review_floor', 'verification_retry'];

function reasoningTarget(packet) {
  const request = packet.reasoning;
  if (request === undefined) return null;
  if (!request || typeof request !== 'object' || Array.isArray(request)
    || typeof request.complexity !== 'string'
    || !Object.hasOwn(effortPolicy.complexityTargets, request.complexity)
    || (request.maxEffort !== undefined && effortRank(request.maxEffort) < 0))
    throw new TypeError('Invalid task reasoning request');

  let minimum = effortRank(effortPolicy.complexityTargets[request.complexity]);
  let reason = 'task_complexity';
  const riskFloor = effortRank(effortPolicy.riskFloors[packet.risk]);
  if (riskFloor > minimum) {
    minimum = riskFloor;
    reason = 'risk_floor';
  }
  const reviewFloor = effortRank(effortPolicy.reviewFloor);
  if (packet.role === 'astra' && reviewFloor >= minimum) {
    minimum = reviewFloor;
    reason = 'review_floor';
  }
  const retryCeiling = effortRank(effortPolicy.verificationRetryCeiling);
  if (packet.role === 'sol' && packet.attempt > 0
    && packet.priorFailure === 'verification' && minimum < retryCeiling) {
    minimum += 1;
    reason = 'verification_retry';
  }
  return {minimum, ceiling:effortRank(request.maxEffort ?? effortPolicy.defaultCeiling), reason};
}

function chooseEffort(capability, target) {
  if (!Array.isArray(capability.reasoningEfforts)) return undefined;
  return effortPolicy.levels.find((level, rank) => rank >= target.minimum
    && rank <= target.ceiling && capability.reasoningEfforts.includes(level));
}

// Pure routing policy. No requests, shell commands, persistence or secrets.
export function route(packet, host) {
  if (!packet || !host || !roles.includes(packet.role)
    || !['low','material','high'].includes(packet.risk)
    || !['public','private','restricted'].includes(packet.dataClass)
    || !opaque.test(packet.runId || '') || !opaque.test(packet.scope || '')
    || !finite(packet.attempt) || !Number.isInteger(packet.attempt)
    || !finite(packet.estimatedTokens) || !finite(packet.estimatedSeconds)
    || !finite(host.now) || !Array.isArray(host.capabilities)
    || !Array.isArray(host.allowedModels) || !Number.isInteger(host.availableSlots) || host.availableSlots < 0)
    throw new TypeError('Invalid routing context');
  if (!['codex','api','claude-native'].includes(host.surface)) throw new TypeError('Unknown surface');
  if (packet.authorized !== true) return result('hold','permission_required');
  if (packet.scope !== host.scope) return result('hold','scope_mismatch');
  if (['refusal','safety','indeterminate'].includes(packet.priorFailure))
    return result('hold','no_automatic_retry');
  if (packet.attempt >= policy.budgets.maxAttempts) return result('hold','attempt_budget');
  if (packet.estimatedTokens > policy.budgets.maxPacketTokens || packet.estimatedSeconds > policy.budgets.maxPacketSeconds)
    return result('hold','packet_budget');
  if (!packet.budget || !finite(packet.budget.remainingTokens) || !finite(packet.budget.remainingSeconds)
    || packet.budget.remainingTokens < packet.estimatedTokens || packet.budget.remainingSeconds < packet.estimatedSeconds)
    return result('hold','remaining_budget');
  if (host.surface === 'claude-native') return result('handoff','gpt_bridge_unverified');
  const {accountId} = host;
  if (!isOpaqueId(accountId)) return result('hold','execution_account_unknown');
  if (host.allowance?.accountId !== undefined && host.allowance.accountId !== accountId)
    return result('hold','allowance_account_mismatch');
  let allowance;
  try { allowance = evaluateAllowance({...host.allowance, now:host.now, maxAgeMs:policy.evidenceMaxAgeMs}); }
  catch { return result('hold','usage_unknown'); }
  if (allowance.dispatch !== 'eligible_subject_to_task_gates') return result('hold',allowance.reason);
  const helper = packet.role === 'terra' || packet.role === 'luna';
  if (helper && (packet.independent !== true || packet.verifiable !== true || packet.risk !== 'low'))
    return result('keep_on_sol','helper_not_suitable');
  if (helper && packet.priorFailure) return result('keep_on_sol','helper_failed_escalate');
  if (host.availableSlots === 0) return result('wait','host_capacity');
  if (helper && (!Number.isInteger(host.activeHelpers) || host.activeHelpers < 0)) throw new TypeError('Invalid helper count');
  const maxHelpers = allowance.mode === 'efficiency' ? 1 : policy.budgets.maxHelpers;
  if (helper && host.activeHelpers >= maxHelpers) return result('wait','helper_capacity');
  const target = reasoningTarget(packet);
  const candidates = policy.models[packet.role];
  let effortUnavailable = false;
  for (const model of candidates) {
    if (!host.allowedModels.includes(model)) continue;
    const rows = host.capabilities.filter(c => c?.model === model && c.accountId === accountId
      && c.surface === host.surface && c.scope === host.scope);
    if (rows.length !== 1) continue;
    const cap = rows[0];
    if (cap.available !== true || !finite(cap.observedAt) || cap.observedAt > host.now
      || host.now-cap.observedAt > policy.evidenceMaxAgeMs || !Array.isArray(cap.dataClasses)
      || !cap.dataClasses.includes(packet.dataClass)) continue;
    const reasoningEffort = target ? chooseEffort(cap, target) : undefined;
    if (target && !reasoningEffort) {
      effortUnavailable = true;
      continue;
    }
    return result('eligible','verified_capability', {role:packet.role, model, mode:allowance.mode,
      fallback:model !== candidates[0], maxHelpers, execution:'not_invoked',
      ...(target ? {reasoningEffort, reasoningReason:target.reason} : {})});
  }
  return result(packet.role === 'astra' ? 'waiting_review' : 'hold',
    effortUnavailable ? 'required_reasoning_unavailable' : 'required_model_unavailable');
}

// Both receipts must come from trusted execution channels. This binds their
// candidate identities without treating a self-reported result as evidence.
export function acceptance({candidateDigest, tests, review, authorInvocationId, now}={}) {
  if (!isDigest(candidateDigest) || !finite(now) || !isOpaqueId(authorInvocationId))
    throw new TypeError('Invalid candidate');
  if (tests?.passed !== true || !isDigest(tests.candidateDigest))
    return result('waiting','tests_required');
  if (tests.candidateDigest !== candidateDigest) return result('waiting','tests_candidate_mismatch');
  if (!review || review.model !== 'gpt-6.2-astra' || review.verdict !== 'pass'
    || review.candidateDigest !== candidateDigest || !isOpaqueId(review.invocationId)
    || review.invocationId === authorInvocationId || !finite(review.completedAt) || review.completedAt > now)
    return result('waiting','independent_astra_required');
  return result('accepted','matching_tests_and_astra', {deploymentAuthorized:false});
}

export function auditProjection(event={}) {
  const out = {schemaVersion:1};
  for (const key of ['runId','packetId']) if (isOpaqueId(event[key])) out[key]=event[key];
  if (roles.includes(event.role)) out.role=event.role;
  if (Object.values(policy.models).flat().includes(event.model)) out.model=event.model;
  if (effortRank(event.reasoningEffort) >= 0) out.reasoningEffort=event.reasoningEffort;
  if (reasoningReasons.includes(event.reasoningReason)) out.reasoningReason=event.reasoningReason;
  if (isDigest(event.candidateDigest)) out.candidateDigest=event.candidateDigest;
  const states=['eligible','hold','wait','handoff','waiting_review','keep_on_sol','accepted','waiting'];
  const reasons=['permission_required','scope_mismatch','no_automatic_retry','attempt_budget','packet_budget','remaining_budget','gpt_bridge_unverified','execution_account_unknown','allowance_account_mismatch','usage_unknown','window_exhausted','below_15','helper_not_suitable','helper_failed_escalate','host_capacity','helper_capacity','verified_capability','required_model_unavailable','required_reasoning_unavailable','tests_required','tests_candidate_mismatch','independent_astra_required','matching_tests_and_astra'];
  if (states.includes(event.status)) out.status=event.status;
  if (reasons.includes(event.reason)) out.reason=event.reason;
  for (const key of ['inputTokens','outputTokens','elapsedMs','cost']) if (finite(event[key])) out[key]=event[key];
  return out;
}
