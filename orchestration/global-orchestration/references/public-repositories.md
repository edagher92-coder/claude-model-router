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
