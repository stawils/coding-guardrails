# Architecture

coding-guardrails is a two-layer proxy that sits between a coding agent and a
local LLM backend (llama-server).

## Request Flow

```
Agent
  │
  │ POST /v1/chat/completions (OpenAI format)
  ▼
coding-guardrails proxy (:8081)
  │
  ├── Layer 1: Forge (reliability)
  │   ├── Convert: OpenAI messages → Forge Message objects
  │   ├── Inject: respond() tool for text fallback
  │   ├── Inference: send to llama-server (via SafeLlamafileClient)
  │   ├── Validate: check response format
  │   ├── Rescue: parse malformed tool calls from text
  │   └── Retry: re-prompt on failures (up to max_retries)
  │
  ├── max_tokens safety net
  │   ├── Forward agent's max_tokens to backend
  │   ├── Normalize max_completion_tokens → max_tokens
  │   └── Default 8192 token cap if none specified
  │
  ├── Layer 2: Coding Guardrails (15 rules)
  │   ├── path_safety      — block /etc/, /proc/, path traversal
  │   ├── command_safety   — block sudo, eval/curl, git destructive ops
  │   ├── network          — block file uploads, SSRF, metadata endpoints
  │   ├── sensitive_files  — block writes to .git/, .ssh/, CI pipelines
  │   ├── secrets          — detect/mask API keys, tokens, private keys
  │   ├── prerequisites    — ensure read-before-edit (prefix matching)
  │   ├── loop_detection   — detect and break stuck agent loops
  │   ├── dup_write        — break identical-content duplicate writes
  │   ├── session_budget   — cap file ops and commands per conversation
  │   ├── sequencing       — suggest running tests after changes
  │   ├── thoroughness     — detect premature terminal submission
  │   └── tool_resolution  — warn on empty/error tool results
  │
  │   Optional (off by default): rules may consult a semantic judge over HTTP
  │   (dlserver :8044) when their patterns matched nothing. See
  │   docs/semantic-judge.md. The proxy never loads a model for this.
  │
  ▼
llama-server (:8080) → GPU inference
  │
  ▼
Response flows back through both layers to agent
```

## Layer 1: Forge (Reliability)

Forge handles the "make it actually work" layer:

- **Context budget (model-specific cliff):** the serving `ContextManager` budgets
  `min(profile_ctx, profile.context_budget or --context-budget)`, default 12000
  tokens, and TieredCompact fires at ~75%. That default encodes a *measurement of
  one model*: the base Qwen3.8-27B collapses to prose at ~20-27K prompt tokens
  (2026-08-31; solid below ~11K; flaky 13-19K regardless of temperature).
  **It does not generalise.** Re-probed 2026-11-19 on `Qwen3.8-27B-pi-adapted`
  (LoRA over the same base): 4/4 tool calls at 16K/24K/32K/49K/65K/98K prompt
  tokens backend-direct (24/24 total), 19/20 through the proxy at a 120000 budget,
  the single miss uncorrelated with length. That profile ships
  `context_budget=120000` (compaction at ~90K). **Qwen4-35B-A3B** (default since
  2026-12-17 as the DFlash2 profile; MTP sibling since 2026-12-10) holds tool calls at 104,649 prompt tokens and retrieves a needle at
  117,641, so its profile ships `context_budget=110000` (compaction at ~82K).
  Long-horizon *quality* at 80-120K is unmeasured; the probes only rule out prose
  fallback and retrieval failure. `--reasoning-replay keep-last` (default) delivers thinking to the
  agent in `reasoning_content` — forge >=0.7.5's converter default `none`
  would silently drop it from the wire.
- **Rescue parsing** — When the model outputs tool calls as text (not JSON),
  Forge parses them out and converts to proper tool call format
- **Validation** — Ensures tool call arguments are valid JSON and match
  the declared tool schema
- **Retry with nudge** — On failure, re-prompts with guidance
- **respond() injection** — Adds a `respond` tool so the model can produce
  plain text responses

### SafeLlamafileClient

Our `SafeLlamafileClient` extends Forge's client without modifying Forge itself:

- Forwards `max_tokens` to the backend (Forge ignores this by default)
- Normalizes `max_completion_tokens` → `max_tokens` for llama-server
- Injects a default 8192 token cap to prevent runaway generation
- No modifications to Forge required — `pip install forge-guardrails` works as-is

**Forge floor (>=0.8.1), ceiling (<0.10):** we pass `reasoning_replay` into Forge's response
converters (0.7.5+) and `extra_headers` through the send wrappers (0.8.0+);
0.8.1 additionally ships the malformed-tool-call 500 rescue. The client's
send overrides are thin wrappers around Forge's own paths — Forge owns the
500 rescue, argument decoding, credentials, and envelope guards, so upgrades
land automatically instead of being shadowed by stale copies.

## Layer 2: Coding Guardrails (Safety)

13 composable rules:

- **Hard blocks** — Immediately prevent dangerous actions (path traversal,
  destructive commands, secret exfiltration, network uploads)
- **Soft nudges** — Suggest best practices (read before edit, run tests,
  break loops, respect budgets)
- **Stateful** — Prerequisites, sequencing, loop detection, duplicate write, and session
  budget track tool call history
- **Lint gate** — Runs the right linter per language (ruff/biome/gofmt) on edited
  files; blocks or nudges on findings so local models can't silently ship or touch
  lint defects

### Tool Name Matching

All rules use **prefix matching** for tool names. This means:
- `edit` matches `edit`, `edit_file`, `Edit`, `EDITOR`
- `read` matches `read`, `read_file`, `Read`, `READ_FILE`
- `bash` matches `bash`, `shell`, `Bash`

Works with Pi, Claude Code, Aider, OpenCode, Continue, and any other agent
without per-agent configuration.

## Configuration

Each rule is independently configurable via `guardrail-config.yaml`:

```yaml
path_safety:
  enabled: true
  blocked_prefixes: ["/etc/", "/sys/"]

command_safety:
  enabled: true

network:
  enabled: true
  block_uploads: true

sensitive_files:
  enabled: true

loop_detection:
  enabled: true
  nudge_threshold: 3
  block_threshold: 5

session_budget:
  enabled: true
  max_file_ops: 1000
  max_commands: 2000
```

Rules can be:
- **Disabled** — `enabled: false`
- **Softened** — change block to nudge
- **Customized** — add/remove blocked commands, paths, patterns, thresholds

## Key Files

| File | Purpose |
|---|---|
| `proxy/server.py` | Asyncio HTTP server, routing, SSE streaming |
| `proxy/handler.py` | Layer 1 → Layer 2 pipeline, structured logging |
| `proxy/client.py` | SafeLlamafileClient (max_tokens forwarding) |
| `server/` | `cg server` — build, download, start/stop, version |
| `middleware.py` | Rule composition, `check()` / `record()` API |
| `rules/*.py` | 13 individual rule implementations |
| `config.py` | YAML config loading with env var expansion |
| `models/profiles.py` | Model hardware and sampling characteristics |
| `eval.py` | Eval scenario runner |

## Logging

The proxy produces structured, readable logs:

```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
>> POST /v1/chat/completions
   msgs=30 tools=6 stream=True model=Qwen3.8-27B-UD-Q3_K_XL

──────────────────── ▸ LAYER 1 · Forge ◂ ────────────────────
🔧 Calling model (7 tools, 30 msgs, max 3 retries)
✅ Layer 1 complete (6.9s, 1 tool calls: edit(path=src/main.py))

────────────────── ▸ LAYER 2 · Guardrails ◂ ──────────────────
  ✅ edit — allowed
✅ Request PASSED (0ms)
```

Blocks show:
```
  🚫 read — BLOCKED [blocked prefix: /etc/passwd matches /etc/]
     ↳ Path '/etc/passwd' is outside the allowed workspace.
⛔ Request BLOCKED by Layer 2 (0ms)
```
