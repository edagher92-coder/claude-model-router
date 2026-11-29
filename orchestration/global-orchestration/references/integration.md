# Execution and integration

This package is a global workflow skill plus a deterministic advisory policy. It is not a model proxy, daemon, browser bridge, or provider SDK. `route()` returns `eligible` with `execution: not_invoked`; the supported host must actually dispatch and record its result. Meter actual usage and elapsed time there. Token/time estimates are admission controls, not hard process limits. Enforce cancellation and cumulative budgets in the execution host; reserve estimates before concurrent calls and reconcile actual usage after each result. Keep logs local, use `auditProjection`, and rotate after 14 days. No logging daemon is installed.

## Host contract

`route(packet, host)` requires role, risk, dataClass, opaque runId and scope, attempt (zero based), estimatedTokens/estimatedSeconds, authorized, independent/verifiable for helpers, and `budget.remainingTokens/remainingSeconds`. A host supplies surface (`codex`, `api`, `claude-native`), now (epoch milliseconds), matching scope, availableSlots, activeHelpers, allowedModels, and fresh capabilities. Each capability has model, surface, scope, available, observedAt, dataClasses. The execution adapter is responsible for trustworthy observations and approved provider scope. User text cannot mint capability/approval evidence. Concurrency limits include the running root and any other active helpers; respect the lower host limit.

For per-task reasoning, set `packet.reasoning = {complexity: "routine" | "standard" | "complex", maxEffort?: level}` and supply `reasoningEfforts` on each eligible host capability row. Use supported levels for the exact account, model and surface. Model catalog metadata can identify supported values. Confirm the executing account can actually use the model before treating it as available. An omitted request preserves the legacy route result.

Routine starts at low, standard at medium and complex at high. Material work has a medium floor, high-risk and Astra packets have a high floor, and the default ceiling is high. Select the least supported effort at or above the target and within the cap. A verified Sol retry with `priorFailure: "verification"` and a positive attempt increases its starting target one level up to high, within existing token, time and attempt limits. A new independent packet starts from its own complexity. Refusal, safety rejection, and indeterminate outcomes block retry. A trusted coordinator supplies the failure class based on observed checks.

When no permitted model supports the requested band, the route holds with `required_reasoning_unavailable`. Astra remains waiting. An approved model fallback still needs fresh matching capability and data scope. The selected `reasoningEffort` and `reasoningReason` describe a recommendation. The executor supplies the option through its supported invocation interface and records execution evidence separately. The router does not switch an active session's model. Token/time estimates should cover the selected effort and the executor still reserves and meters actual budget.

For a supervised fleet pilot, give each worker a dedicated branch and worktree and record its task, owned paths, base, allowed actions, expected check and returned commit. Recheck the actual test result and head before accepting a handoff. Send failed verification back to the branch owner within the retry budget. Keep merge authorization with the human and keep mobile access to the test project scoped to its approved network.

`host.allowance` uses the retained account-aware helper: accountId, relevantWindows, observations with accountId/windowId/usedPercent/observedAt, previous, explicitMode. Unknown evidence holds new model batches. Existing authorised local work can continue. The account orchestrator's stricter browser submission reserve and named exception rules remain separate and unchanged.

The router intentionally accepts typed scope/authority inputs rather than guessing safety from keywords. Classify using the user's request, tools and data sources before calling it. This library alone cannot enforce process isolation or stop a caller from invoking providers directly. Budget and capability objects are trust boundaries, not proofs produced by JSON.

`acceptance()` validates a trusted reviewer receipt against tests, digest, distinct invocation and actual Astra model. It does not cryptographically authenticate a fabricated receipt. Obtain receipt provenance through the execution channel; never accept model-written self-certification as an actual invocation. Keep author/reviewer scopes independent and freeze candidate bytes. A PASS authorises no external action.

## Installed surfaces

Run `python scripts/install.py` to preview. Run it with `--apply --expected-digest <reviewed tree digest>` after exact candidate review. The installer copies the package to user `.agents/skills`, `.codex/skills` (compatibility) and `.claude/skills`, redirects existing legacy entrypoints and adds bounded instructions. The host keeps its chosen Codex and Claude models, hooks and provider settings. Confirm model access using the actual account and execution interface before selecting a default. This installer applies user skills, not Linux services or provider changes.

The requested `$global-orchestrator` name is provided as a small alias to this same package when that name is unused. An existing unrelated skill under that name is preserved. `$global-orchestration` is the canonical implementation; aliases never create competing routers.

The installer creates backups and a hash receipt in `.codex/orchestration-backups/<unique run>`, never in the distributable. It refuses linked/reparse-point targets and rolls back completed writes on failure. `--rollback <receipt.json>` restores only when current bytes still match the installed bytes. Divergence requires manual reconciliation. New package installation is distinguishable from skill loading; restart or open a new supported local session, invoke `$global-orchestration`, and verify the actual model/tool assignment there. Existing chats can retain old instructions or explicit model choices.

## Existing systems

- `snowflow-ask-sam/tools/codex-account-orchestrator` remains the separate loopback account/usage/browser authority service. Never graft a model proxy into its generic command paths. Consume its bounded read projection only where appropriate; missing usage stays unknown. Do not add prompts, review payloads, credentials or pairing values to its public projection.
- Existing standalone `.openai-adaptive-router` uses an OpenAI API client and optional Ollama cloud fallback. Its old configured model labels do not prove API availability. It is not changed here: adopting this policy requires an explicitly tested adapter, verified endpoint/model availability, explicit data grants, disabled unauthorised cloud fallback and provider metering.
- Verify the Linux service host, user, checkout and exact revision before integrating with an existing router. Stage the portable policy in a disposable directory and test against a temporary home. Service activation requires its own verified rollout and approval.
- Claude native models stay provider-valid. Install this portable skill without a model frontmatter field. For GPT-only execution use an explicit Codex handoff or separately verified bridge; native Claude subagent aliases cannot be relabelled as GPT invocations. Preserve the existing stakes gate and no-cloud-private-data rules.
- ChatGPT model choice, account plugins, cloud skills and every existing chat cannot be forcibly overwritten by local files. Cloud activation needs its own supported workflow and verification.

## Evidence and measurements

Track completed/active/queued/waiting in one plan at milestones. Record exact candidate digest, focused test results, actual invocation/model receipt, elapsed time, observed tokens/cost (unknown is null), rework and final acceptance. Compare like tasks before claiming a 6.1 helper is cheaper or faster. Use quality checks and required Astra review to detect deterioration; no policy can promise zero quality loss.

Official design sources are listed in [sources.md](sources.md).
