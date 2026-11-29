# claude-model-router

Quality-first Claude model routing with cost control, current model metadata, effort settings, usage logging, and safe manual overrides.

This repo provides a small Python router for API traffic. A fast Haiku classifier chooses a tier, then the router dispatches the task to the appropriate model. Every call is logged so you can inspect tier mix, token use, and fallback behavior.

For the shared Codex and Claude project workflow, see [Global orchestration](orchestration/README.md).

## Current model registry

| Tier | Model | API ID | Default use |
|---|---|---|---|
| `haiku` | Claude Haiku 4.5 | `claude-haiku-4-5-20251001` | Mechanical extraction, cleanup, formatting, high-volume subagents |
| `sonnet` | Claude Sonnet 5 | `claude-sonnet-5` | Default coding, drafting, data analysis, tool use, and agentic work |
| `glm` | GLM 5.2 (Ollama bridge) | `glm-5.2:cloud` | Heavy NON-stakes bulk reasoning/drafting between Sonnet and Opus; `stakes=True` skips it (NUMBERS RULE) |
| `opus` | Claude Opus 5 | `claude-opus-5` | Complex architecture, large refactors, enterprise-quality analysis |
| `fable` | Claude Fable 5 | `claude-fable-5` | Frontier reserve for hardest reasoning and failed Opus cases |

## Quick start

```bash
pip install anthropic
export ANTHROPIC_API_KEY=sk-...
python router.py "Summarize this repository and propose next steps"
```

Python usage:

```python
from router import run

reply = run(
    "Refactor this FastAPI endpoint and explain the trade-offs",
    tier="sonnet",      # optional manual override
    effort="high",     # low, medium, high, xhigh, max where supported
    max_tokens=4096,
)
print(reply)
```

## Setup — routing server, Ollama Cloud, offline mode (v5.1)

The router runs on two engines. `python router.py --doctor` checks both and
prints a PASS/FAIL table with the exact fix for every failing row (no tokens
spent, no secrets printed; exit 0 when at least one engine is ready).

**Anthropic engine** — `pip install anthropic` + `ANTHROPIC_API_KEY` (or
`ANTHROPIC_AUTH_TOKEN`).

**Ollama bridge** — resolved as a priority chain; the first *ready* base wins:

1. `CLAUDE_ROUTER_OLLAMA_URL` — one URL **or a comma-separated list**. Point it
   at a daemon on your machine, or at a routing server on your tailnet
   (e.g. `http://<tailscale-host-or-100.x-ip>:11434` with *Expose Ollama to
   the network* enabled in the Ollama app). A daemon signed in to an Ollama
   account runs `:cloud` tags through that same endpoint — no API key needed
   on the client. Defaults to `http://localhost:11434`.
2. `https://ollama.com` — appended automatically when `OLLAMA_API_KEY` is set
   (Ollama Cloud direct; the backstop when no daemon is reachable). Note:
   ollama.com answers unauthenticated probes but rejects generation without a
   key, and doctor flags exactly that.

```bash
# Typical multi-PC tailnet setup (client side):
export CLAUDE_ROUTER_OLLAMA_URL="http://<routing-server>:11434,http://<second-pc>:11434"
export OLLAMA_API_KEY=...        # optional: Ollama Cloud as the final backstop
export GLM_OLLAMA_TAG=glm-5.2:cloud   # optional tag override (CLAUDE_ROUTER_GLM_MODEL wins over it)
python router.py --doctor
```

On Windows, `setup-windows.ps1` does the same in one command (persists the env
vars for the user, then runs doctor):

```powershell
.\setup-windows.ps1 -RoutingServer "http://<tailscale-ip>:11434" -OllamaApiKey "<key>"
```

Behaviour by environment (each engine degrades honestly, never silently):

| Anthropic | Bridge | Mode |
|---|---|---|
| ready | ready | Full ladder: `haiku -> sonnet -> glm -> opus -> fable` |
| ready | down | Claude-only: `glm` dispatch falls back to `sonnet`; escalation skips nothing else |
| missing | ready | **OFFLINE**: non-stakes work routes to the bridge, Claude tiers are skipped in escalation, and any **stakes** task (explicit `stakes=True` **or** a customer money/legal keyword in the text) refuses rather than run on the bridge (NUMBERS RULE) |
| missing | down | `RouterSetupError` pointing at `--doctor` |

## Subscription-first auth (local, interactive machines only)

On a laptop where the Claude Code CLI is signed in (`claude auth login`), the
Claude tiers run through `claude -p` (tools off, prompt on stdin, API-key
variables hidden from the child) and bill the Claude subscription. The API key
is the fallback. Anthropic's terms keep subscription OAuth inside Claude Code,
so the router never lifts the login token into a raw API call.

| Situation | Claude auth used |
|---|---|
| `CI` set (GitHub Actions) | API key, always |
| `ROUTER_AUTH=key` (set this on every server) | API key |
| Claude Code CLI signed in | subscription via `claude -p`; a failed run falls back to the key |
| `ROUTER_AUTH=subscription` | subscription only, no key fallback |
| otherwise | `ANTHROPIC_API_KEY` / `ANTHROPIC_AUTH_TOKEN`, else offline |

`python router.py doctor` prints one `auth:` row per provider (Claude, OpenAI,
xAI Grok, Gemini, Qwen, Ollama Cloud): subscription login, API key, or none.
The checks are local status commands and credential-file presence only. They
make no model call and print no secret. `setup-windows.ps1` walks through the
vendor logins; `-SkipLogins` skips that step.

## What changed in v5.1

- GLM 5.2 (`glm` tier) between Sonnet and Opus via the Ollama bridge, with the
  NUMBERS RULE `stakes=True` guard and one-strike escalation.
- Multi-base bridge chain: comma-separated `CLAUDE_ROUTER_OLLAMA_URL` + automatic
  Ollama Cloud backstop when `OLLAMA_API_KEY` is set; first ready base wins.
- OFFLINE (Ollama-only) mode: the router now works with no `anthropic` package
  and no key — classification defaults to the bridge, Claude tiers are skipped,
  stakes tasks are refused with a clean `RouterSetupError`.
- `python router.py --doctor` setup check and `--registry`/`--tier`/`--stakes`/
  `--effort` CLI flags.
- Env is read at call time everywhere (a long-lived server picks up key
  rotation and URL changes without a restart).

## What changed in v5.0

- Added a structured `MODEL_REGISTRY` with API IDs, labels, roles, context windows, output caps, pricing fields, and availability.
- Updated routing tiers for Haiku 4.5, Sonnet 5, Opus 5, and Fable 5.
- Added explicit effort control through `output_config={"effort": ...}` for supported models.
- Added manual tier override via `run(..., tier="opus")`.
- Added safe fallback from Fable access errors to a lower available tier.
- Added environment-variable model overrides for account-specific aliases.
- Improved CSV logging with timestamp, tier, model ID, effort, tokens, and status.

## Environment overrides

```bash
export CLAUDE_ROUTER_EFFORT=high
export CLAUDE_ROUTER_LOG=router-usage.csv

export CLAUDE_ROUTER_HAIKU_MODEL=claude-haiku-4-5-20251001
export CLAUDE_ROUTER_SONNET_MODEL=claude-sonnet-5
export CLAUDE_ROUTER_OPUS_MODEL=claude-opus-5
export CLAUDE_ROUTER_FABLE_MODEL=claude-fable-5

# Ollama bridge (glm tier) — see the Setup section above
export CLAUDE_ROUTER_OLLAMA_URL="http://<routing-server>:11434"  # or a comma-separated chain
export OLLAMA_API_KEY=...                  # optional Ollama Cloud backstop
export CLAUDE_ROUTER_GLM_MODEL=glm-5.2:cloud   # wins over GLM_OLLAMA_TAG, then the registry default
export CLAUDE_ROUTER_OLLAMA_TIMEOUT=300    # generation timeout in seconds
```

Tier-specific effort overrides are also supported:

```bash
export CLAUDE_ROUTER_SONNET_EFFORT=medium
export CLAUDE_ROUTER_OPUS_EFFORT=xhigh
export CLAUDE_ROUTER_FABLE_EFFORT=high
```

## Benching a hosted provider (Qwen / Gemini / GLM / Grok)

Before any of these is offered to a client, it runs the exact same probe set
as the rest of the fleet (`bench/model_bench.py`) — including the
business-critical **price-honesty**, **tier-math** and **deep-reason** probes.
Each provider is reused through the same OpenAI-compatible adapter and is
controlled purely by env vars / CLI flags — no model id or endpoint is ever
hardcoded, and a provider with no key is skipped cleanly (a printed note,
never a failed run):

| Provider | API key | Base URL override | Bench model list | CLI flags |
|---|---|---|---|---|
| Qwen (Alibaba) | `QWEN_API_KEY` | `QWEN_BASE_URL` | `QWEN_BENCH_MODELS` | `--qwen-models`, `--qwen-list` |
| Google Gemini | `GEMINI_API_KEY` | `GEMINI_BASE_URL` | `GEMINI_BENCH_MODELS` | `--gemini-models`, `--gemini-list` |
| GLM (Zhipu / Z.ai) | `GLM_API_KEY` | `GLM_BASE_URL` | `GLM_BENCH_MODELS` | `--glm-models`, `--glm-list` |
| Grok (xAI) | `XAI_API_KEY` | `XAI_BASE_URL` | `XAI_BENCH_MODELS` | `--grok-models`, `--grok-list` |

> `GLM (Zhipu/Z.ai)` here is a **different thing** from the router's own
> `glm` tier in the model registry above (GLM 5.2 via the Ollama bridge). The
> bench provider is Zhipu/Z.ai's own hosted API — a separate candidate, not
> the same GLM.

```bash
# Find the real model id first — never guess one:
GEMINI_API_KEY=... python bench/model_bench.py --gemini-list

# Then bench it on the full probe set:
GEMINI_API_KEY=... GEMINI_BENCH_MODELS=<id from --gemini-list> \
  python bench/model_bench.py --models ""
```

`--<provider>-list` calls that provider's own `/models` endpoint — the only
source of a real id — and refuses cleanly (exit 1, no call made) if the key
is missing. `[CONFIRM]`: the default base URLs for Gemini, GLM and Grok in
`bench/model_bench.py` (`GEMINI_DEFAULT_BASE`, `GLM_DEFAULT_BASE`,
`XAI_DEFAULT_BASE`) are plausible starting points, not verified endpoints —
confirm the exact domain/path for the account in use (`*_BASE_URL` overrides
the default without a code change). **Qwen has no default base**: its
endpoint is account-specific, so `QWEN_BASE_URL` must be set or the Qwen rows
are skipped with a note (never sent to a generic endpoint). In
`model-bench.yml` every `*_BASE_URL` is read from **repository secrets only**
— this repo is public and GitHub prints Variables unmasked in the Actions
log. No base URL is ever printed or written into a report. Elie's first Gemini candidate is
"Gemini 3.8 Flash"; its exact API model id is `[CONFIRM: exact Gemini 3.8
Flash model ID]` — get it from `--gemini-list` once `GEMINI_API_KEY` exists,
rather than typing a guessed id into `GEMINI_BENCH_MODELS`.

Every bench row (any provider) records `latency_s` and `tokens` per probe
next to the pass/fail score — and the markdown report totals tokens per
model — so capability, speed and volume can all be weighed together.
**No `$`/Mtok price table lives in `bench/model_bench.py`** (unlike
`bench/frontier_bench.py`'s `PRICES` dict, which is scoped to the Anthropic
and OpenAI entrants it benches, and `router.py`'s `MODEL_REGISTRY`, which
prices the router's own fixed internal tiers) — pricing for these four
candidate providers was left out rather than guessed; add verified
`input_usd_per_mtok`/`output_usd_per_mtok` once confirmed.

## Files

- `router.py` — classifier, registry, dispatch, fallback, doctor, and usage log.
- `subscription_auth.py` — subscription-first Claude auth (`claude -p`), the `ROUTER_AUTH`/`CI` rules, and the doctor's per-provider auth rows.
- `hq_orchestrator/` — MCP server for the tri-agent handoff protocol (see below),
  including two-tier delegation (`orchestrate_task`: Opus sub-manager returns child
  envelopes, executed cheapest-first, depth-capped).
- `ORCHESTRATION.md` — the Fable-leads / Opus-manages / fleet-executes policy.
- `bench/model_bench.py` — weekly Ollama fleet bench (extract / summarise / code /
  reasoning / price-honesty / tier-math / deep-reason); dated reports in
  `bench/reports/`; `model-bench.yml` runs it Mondays once the `OLLAMA_API_KEY`
  secret is set. Also benches hosted candidate providers — Qwen, Google
  Gemini, GLM (Zhipu/Z.ai) and xAI Grok — on the identical probes via a
  shared OpenAI-compatible adapter; see "Benching a hosted provider" below.
- `tests/` — offline test suite (no network, no keys): `python -m pytest tests/`.
- `MODEL-ROUTING-POLICY.md` — quality-first routing policy for Claude Code / cowork sessions.
- `router-usage.csv` — generated locally at runtime; do not commit sensitive logs.
- `LICENSE` — MIT.

## Safety notes

Do not commit API keys, private transcripts, local machine paths, session IDs, or customer data. Manual model overrides are respected.

## Local Google Drive / Claude HQ sync

For a local Windows sync folder such as:

```text
<drive>:\path\to\Claude HQ\.git
```

pull the branch or merge the PR from GitHub on that machine, then let Google Drive for Desktop sync the working tree. The chat connector cannot directly write to a local drive-letter path, so GitHub is the safe source of truth for the code change.

## License

MIT licensed. Built by Elie Dagher — Snowflow NSW, Slushieco, ReGen Labs Engineering, DISPATCHIQ.

## hq-orchestrator (MCP server)

`hq_orchestrator/` implements the tri-agent handoff protocol defined in
`edagher92-coder/.github` under `orchestration/handoff/` (contract v1.0):
Fable 5 dispatches task envelopes; this server validates them, assembles the
worker prompt (system card + skill packs + context files + dependency
artifacts), calls Opus 5 / Sonnet 5 / Haiku with a forced `submit_result`
tool so replies always parse, validates the result envelope, and persists
everything under a runs directory.

```bash
pip install "mcp[cli]" anthropic
export ANTHROPIC_API_KEY=sk-...
export HQ_CARDS_DIR=/path/to/.github/orchestration/system-cards
export HQ_SKILLS_DIRS=/path/to/.github/claude-defaults/skills:/path/to/.github/orchestration/skills/packs
python -m hq_orchestrator.server
```

Tools: `delegate_task`, `get_task_status`, `read_artifact`, and
`route_to_automation` (refuses without a named human approver). Core logic is
stdlib-only and fully tested without network: `python -m pytest tests/test_hq_orchestrator.py`.
