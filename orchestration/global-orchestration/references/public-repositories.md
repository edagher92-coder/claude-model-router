# Three selected public orchestration sources

Selected for fit with the existing system, official maintainers, inspectable source and permissive licensing. This is a task-specific shortlist, not a claim that these are universally the top three or cheapest frameworks. Source revisions are pinned; no upstream code was executed or dependency installed.

| Project | Inspected revision / licence | Reused in this system |
|---|---|---|
| [OpenAI Agents Python](https://github.com/openai/openai-agents-python) | `cecd9eb2152c5b1d617bacb7cedbec726cf7ab45`, MIT | Code controls orchestration and structured quality branches. Sol retains ownership; review/failure gates are deterministic. |
| [Anthropic Claude cookbooks](https://github.com/anthropics/claude-cookbooks) | `8ad5de647d4f0f50c95d74aabc8aa20a3f70cdd3`, MIT | Separate routing, parallel independent packets and evaluator/repair cycles. Review failures return concrete work to the owner rather than becoming automatic acceptance. |
| [LangGraph](https://github.com/langchain-ai/langgraph) | `3e3dbd42c5329dd404669ccd923c005c814bee3a`, MIT | Explicit next-step versus terminal states. Unknown capabilities, exhausted budgets and missing review produce hold/wait states instead of loops. |

Pinned examples:

- [OpenAI deterministic orchestration](https://github.com/openai/openai-agents-python/blob/cecd9eb2152c5b1d617bacb7cedbec726cf7ab45/examples/agent_patterns/deterministic.py)
- [Anthropic basic workflows](https://github.com/anthropics/claude-cookbooks/blob/8ad5de647d4f0f50c95d74aabc8aa20a3f70cdd3/patterns/agents/basic_workflows.ipynb)
- [LangGraph conditional routing](https://github.com/langchain-ai/langgraph/blob/3e3dbd42c5329dd404669ccd923c005c814bee3a/libs/cli/js-examples/src/agent/graph.ts)

The production policy helper is independently authored and dependency-free. The upstream examples depend on their own SDKs, so copying their runtime scaffolding into the account orchestrator would add a second execution framework. Reuse the patterns here; keep any verbatim licensed example as a reference with its full licence and pinned provenance. No upstream example grants account, provider or deployment permissions.

Microsoft Agent Framework could not be verified through the available public/connected path in this session and was excluded rather than relying on a stale search result. The selected projects' model defaults, safety claims and prices were not imported.

## Adaptive effort and worker supervision

These sources informed the local additions. The implementation stays in the existing router.

| Source | Adopted approach |
|---|---|
| [Indiekitai Codex Orchestrator skill](https://github.com/indiekitai/codex-orchestrator/blob/main/SKILL.md) | Assign one owner and isolated worktree per packet. Keep one record of commits, checks and unresolved work. The helper is optional. |
| [Cjbuilds Codex Orchestration skill](https://github.com/Cjbuilds/Codex-Orchestration/blob/main/plugins/codex-orchestration/skills/codex-orchestration/SKILL.md) | Separate nominal model support from account readiness and execution. Match capability and effort to the exact host and model. |
| [wwhsaber Codex Orchestrator skill](https://github.com/wwhsaber/codex-orchestrator/blob/main/skills/codex-orchestrator/SKILL.md) | Give workers explicit outcomes, file ownership, constraints and verifiers. Recheck the actual result at integration. |
| [Codex on Crack skill](https://github.com/ethanplusai/codex-on-crack/blob/9dee6ca9aaa73e0008123eff872871e88b94a12a/plugins/codex-on-crack/skills/crack/SKILL.md) | Verify model and effort as a pair, preserve the root choice, and record recommendations separately from invocations. Keep retries bounded. |
| [Orchestrator.inc review loop](https://docs.orchestrator.inc/guides/review-loop/) | Route failed checks to the owning worker. Keep review evidence and explicit merge approval separate. Assess its desktop and phone workspace independently. |
| [OpenAI Symphony](https://openai.com/index/open-source-codex-orchestration-symphony/) | Per-task workspaces, bounded attempts and durable stop states. The pilot uses a manual dispatcher, without a continuously running issue tracker service. |
| [AdaReasoner](https://github.com/ssmisya/AdaReasoner) | Use intermediate verification evidence to decide whether a task needs a more capable next step. Its visual tool training stack is outside this integration. |
| [Codex discussion #49977](https://github.com/openai/codex/discussions/49977) and [Codex app-server capabilities](https://learn.chatgpt.com/docs/app-server) | Select effort independently for each packet, step up on bounded retry, and reset for fresh work. The discussion is a proposal. Actual supported levels come from the execution host. |

[GitHub topic indexes](https://github.com/topics/agent-orchestration) and [the curated list](https://github.com/vivy-yi/awesome-agent-orchestration) are discovery aids. These changes were written locally from the patterns above. No upstream package, worker skill, automation, or provider adapter was added to the runtime.
