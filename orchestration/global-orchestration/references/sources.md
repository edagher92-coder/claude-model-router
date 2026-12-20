# Official source decisions — checked 29 November 2026

- OpenAI Agents SDK: code-driven orchestration, agent tools versus handoffs. Adopt one Sol integration owner and deterministic gate logic. https://openai.github.io/openai-agents-python/multi_agent/
- OpenAI model guide: documented 6.2 Sol/Astra; availability still requires runtime/interface evidence. https://developers.openai.com/api/docs/guides/latest-model
- Codex subagents: host capability/model/permission boundaries; role files and explicit selection do not switch the root. https://learn.chatgpt.com/docs/agent-configuration/subagents
- Codex skills: user `.agents/skills`, progressive discovery and explicit invocation. https://learn.chatgpt.com/docs/build-skills
- Codex configuration: use root `model` default, preserve unrelated settings. https://learn.chatgpt.com/docs/config-file/config-reference
- Agent Skills specification: portable `SKILL.md` frontmatter with name/description, relative references and scripts; no model-enforcement guarantee. https://agentskills.io/specification
- Claude skills: native user `.claude/skills` and invocation behaviour; cloud/account scope separate. https://code.claude.com/docs/en/skills
- Claude subagents/model config: use only provider-valid aliases/models; don't invent cross-provider availability. https://code.claude.com/docs/en/sub-agents and https://code.claude.com/docs/en/model-config
- TypeSafe index: narrow typed advisory decisions; deterministic code owns execution. Existing local Jev command returned `proceed_full`, `shadow`, `jev_used:false`, reason `disabled or bypass jev`. It was not enabled or claimed as a model invocation. https://docs.typesafe.ai/llms.txt

These sources inform design. Local tests, installed bytes, actual invocation receipts and remote deployment acceptance are separate evidence categories.
