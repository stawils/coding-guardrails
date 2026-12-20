# coding-guardrails

[![PyPI](https://img.shields.io/pypi/v/coding-guardrails.svg)](https://pypi.org/project/coding-guardrails/)
[![CI](https://github.com/stawils/coding-guardrails/actions/workflows/ci.yaml/badge.svg)](https://github.com/stawils/coding-guardrails/actions/workflows/ci.yaml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

![coding-guardrails blocking an out-of-workspace read and the agent recovering](https://raw.githubusercontent.com/stawils/coding-guardrails/main/docs/demo.png)

An OpenAI-compatible proxy between a coding agent and a local LLM. It adds
tool-call reliability, context compaction, and call-time policy enforcement to
models that otherwise mis-call tools or execute unsafe commands. It does not
host models, manage agent workflows, or require changes to the agent.

Works with any agent that speaks OpenAI chat completions (Pi, Claude Code,
OpenCode, Aider, Continue, Cline, Roo) and any OpenAI-compatible backend
(llama-server, Ollama, Llamafile, vLLM). Python 3.12+.

## Install and run

```bash
pip install coding-guardrails

# 1. Build the pinned llama-server binaries (two flavors: main and dspine)
coding-guardrails server build

# 2. Download a model and its drafter (default profile shown)
coding-guardrails server download Qwen4-35B-A3B-UD-IQ3_XXS-dflash2

# 3. Start the backend on :8080
coding-guardrails server start -m Qwen4-35B-A3B-UD-IQ3_XXS-dflash2

# 4. Start the proxy on :8081
coding-guardrails serve \
  --backend-url http://localhost:8080 \
  --model Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 \
  --port 8081 \
  --context-budget 110000
```

Point the agent at `http://localhost:8081/v1` with API key `not-needed`.

For a managed setup, `coding-guardrails up` starts the proxy and lazy-loads the
backend on demand. The GPU model unloads after 90 seconds idle, with a VRAM
gate and request queue in front of it.

```bash
coding-guardrails up                    # default profile, proxy :8081, backend :8080
coding-guardrails up --vram-margin 0.0  # shared desktop GPU with a known baseline
coding-guardrails status                # process, backend, and GPU state
coding-guardrails down                  # stop proxy and unload backend
```

Already running llama-server or another compatible backend? Skip `server build`
and `server start`, then point `--backend-url` at it.

Check the proxy and request path:

```bash
curl http://localhost:8081/v1/models
curl http://localhost:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-UD-IQ3_XXS-dflash2",
       "messages":[{"role":"user","content":"Reply OK"}],
       "max_tokens":16}'
```

The proxy validates the `model` field and returns HTTP 400 for unknown ids.
Provider-prefixed forms such as `coding-guardrails/<id>` resolve to the served
id and log a warning. `--allow-any-model` disables that check for clients that
use the field as a job label.

Agent setup examples for Pi, Aider, Continue, Cline, Claude Code, OpenCode, and
generic OpenAI clients are in [docs/agents.md](https://github.com/stawils/coding-guardrails/blob/main/docs/agents.md).

## Request pipeline

```
agent -> :8081 proxy -> Forge (Layer 1) -> guardrails (Layer 2) -> :8080 backend
```

- **Preprocessing:** fixes empty user messages and strips stale assistant text.
- **Forge:** rescue-parses malformed tool calls, validates arguments against the
  tool schema, retries with corrective prompts, captures thinking and replays it
  according to `--reasoning-replay`, and compacts context when the prompt exceeds
  the configured budget.
- **Guardrails:** 15 rules inspect tool calls before they execute. Blocks return
  a text explanation to the agent instead of an empty tool call, which gives the
  model an explicit recovery path.
- **Response shaping:** usage counts are attached to normal and SSE responses
  (streaming usage is emitted when the client sends
  `stream_options.include_usage`).

Requests that contain no coding tools (`bash`, `read`, `edit`, `write`) skip the
tool-enforcement prompt and pass through unchanged.

### Thinking and context

Thinking is on by default because the shipped models reason by design.
`--auto-no-thinking` (default off) forces `enable_thinking=false` on plain
requests. For Qwen4, `reasoning_effort` values are validated against the
template's supported levels (`off`, `low`, `high`, `xhigh`). Nested or invalid
values are normalized before the request reaches the backend.

`--thinking-budget-tokens` caps plain-path reasoning (default 4096). If a model
spends the budget and returns empty content, the proxy retries once with
thinking off. `--reasoning-replay` controls delivery: `keep-last` puts the latest
thinking in `reasoning_content`, `full` merges it into content, `none` drops it
from the response.

`--context-budget` controls Layer-1 compaction (default 12000). Profiles may
override it: Qwen4 ships 110000 and Qwen3.8-27B-pi-adapted ships 120000. The
default was set from the base Qwen3.8-27B tool-call cliff at 20-27K tokens.
That cliff is model-specific and does not reproduce on Qwen4 or the pi-adapted
LoRA, which hold tool calls at 98K-105K prompt tokens.

## Guardrail rules

All 15 rules are configured in
[configs/guardrail-config.yaml](https://github.com/stawils/coding-guardrails/blob/main/configs/guardrail-config.yaml)
and documented in [docs/rules.md](https://github.com/stawils/coding-guardrails/blob/main/docs/rules.md).
Rules match tool names by prefix, so `edit` applies to `edit_file` and `Edit`.

| Rule | Default action | What it checks |
|---|---|---|
| `path_safety` | block | File access outside the workspace or inside blocked system prefixes |
| `command_safety` | block | Destructive commands, privilege escalation, pipe-to-shell, encoded payloads, git destructive operations, environment and argument injection |
| `network` | block | Outbound uploads and cloud-metadata SSRF patterns |
| `sensitive_files` | block | Writes to `.git`, CI configuration, SSH material, and similar paths |
| `secrets` | block or mask | API keys, tokens, and private keys in tool arguments |
| `canary` | block | Tool calls that echo the planted context-exfiltration token |
| `input_scanning` | mark | Prompt-injection signatures in inbound messages, with spotlighting after tainted tool results |
| `prerequisites` | nudge to block | Edits to files that have not been read |
| `loop_detection` | nudge to block | Repeated identical tool calls |
| `dup_write` | nudge to block | Repeated identical file writes |
| `session_budget` | nudge to block | Per-conversation limits on file operations and commands |
| `thoroughness` | nudge | Premature terminal submission |
| `sequencing` | nudge | Code edits with no test run afterward |
| `tool_resolution` | nudge | Empty or error tool results that the model retries blindly |
| `lint` | nudge or block | Linter findings on edited files (ruff, biome, gofmt, and configured tools) |

Shell commands are inspected for file writes and reads. Heredoc, `tee`, `echo`/
`printf` redirect, and `sed -i` writes are projected into edit-class calls so
`path_safety`, `sensitive_files`, `prerequisites`, `dup_write`, and `lint` judge
them like `write`/`edit` calls. Shell reads such as `cat` and `head` count as
reads for the prerequisite rule. Extraction is conservative: unknown shapes are
ignored rather than guessed.

The optional semantic judge adds a model-based check after deterministic command
patterns miss. It is off by default, fails open on timeout, and is configured
under `judge` in the config file. See
[docs/semantic-judge.md](https://github.com/stawils/coding-guardrails/blob/main/docs/semantic-judge.md).

## Models and profiles

Profiles live in
[src/coding_guardrails/models/profiles.py](https://github.com/stawils/coding-guardrails/blob/main/src/coding_guardrails/models/profiles.py).
Each profile records sampling defaults, boot flags, context size, and VRAM
requirements. `coding-guardrails models` lists them.

The default since v0.31.0 is `Qwen4-35B-A3B-UD-IQ3_XXS-dflash2`: the
Qwen4-35B-A3B target with the RadixArk DFlash2 Q8_0 block drafter (Apache-2.0,
395M parameters, block size 8, `--spec-draft-n-max 7`). The MTP sibling
`Qwen4-35B-A3B-UD-IQ3_XXS` uses the same target shards and the in-GGUF MTP head,
so it needs no drafter file.

| Profile | Model and drafter | Disk | VRAM gate | Context | Decode |
|---|---|---|---:|---:|---|
| `Qwen4-35B-A3B-UD-IQ3_XXS-dflash2` | Qwen4 35B/3B-active MoE + DFlash2 Q8_0 | 28.73 + 0.43 GB | 18.2 GB | 131K | ~222 tok/s warmed |
| `Qwen4-35B-A3B-UD-IQ3_XXS` | Qwen4 35B/3B-active MoE, MTP built in | 28.73 GB | 18.2 GB | 131K | 86-123 tok/s |
| `Qwen3.8-27B-pi-adapted` | Qwen3.8-27B + pi LoRA + DSpine | 13.76 GB | 18.3 GB | 160K | 60-63 tok/s |
| `Qwen3.8-27B-UD-Q3_K_XL` | Qwen3.8-27B + DSpine | 13.44 GB | 17.8 GB | 120K | ~84 tok/s |
| `Qwen3.5-9B-UD-Q4_K_XL` | Qwen3.5-9B, MTP built in | 5.7 GB | 18.1 GB | 200K | ~53 tok/s |
| `Qwen3.6-27B-UD-Q4_K_XL` | Qwen3.6-27B | 17.9 GB | 19.5 GB | 48K | 20-30 tok/s |
| `Inkling-2-Mini-IQ4_NL` | Inkling 2 Mini looped MoE | 17.63 GB | 19.0 GB | 98K | 40-53 tok/s |
| `flint-UD-Q3_K_XL` | Flint 39.8B/2.5B-active MoE | 18.49 GB | 19.9 GB | 128K | ~107 tok/s |
| `MiniCPM5-2B-Q4_K_M` | MiniCPM5 2B | 1.56 GB | ~3.0 GB | 131K | ~182 tok/s |
| `LFM3-1.7B-Q8_0` | LFM3 1.7B | 1.72 GB | ~4.5 GB | 256K | ~150 tok/s |
| `LFM2.5-2.6B-BF16` | LFM2.5 2.6B | 5.4 GB | 9.0 GB | 128K | ~113 tok/s |
| `Ornith-1.0-9B-Q8_0` | Ornith 1.0 9B | 9.5 GB | 18.0 GB | 200K | ~50 tok/s |
| `gemma-4-26B-A4B-it-qat-UD-Q4_K_XL` | Gemma 4 26B-A4B QAT | 14.25 GB | 19.8 GB | 200K | ~40+ tok/s |

Decode numbers were measured on an RTX 3090 Ti with q8_0 KV cache unless noted.
Disk and VRAM values are profile budgets, not guarantees for every desktop
baseline. Full model notes, boot commands, and caveats are in
[docs/models.md](https://github.com/stawils/coding-guardrails/blob/main/docs/models.md).

### Drafters and llama.cpp flavors

Two llama.cpp trees are pinned in `src/coding_guardrails/server/version.py`:

- `main`: ggml-org master at `6d44fea7e` (tag `b13382`, 2026-12-16), which
  includes the Qwen4 DFlash2 `target_feature_tap` fix (#33695). Used by Qwen4,
  Inkling, Flint, LFM3, Gemma 4, and Qwen3.5/3.6/3.8.
- `dspine`: Ajay9o9 fork at `4703b7d6` (2026-11-21) with the DSpine draft commit,
  used by the Qwen3.8-27B profiles. DSpine is not upstream yet (#31941).

`cg server download <profile>` also fetches the profile's drafter. A drafter
entry may declare a SHA-256 and metadata patch. The published Qwen4 DFlash2 Q8_0
GGUF predates `b13382` and omits `dflash.target_feature_tap`. Without it llama.cpp
falls back to the layer-input tap, dropping acceptance from 0.575 to 0.372 and
decode from ~222 to ~157 tok/s. `download_drafter` verifies the file hash and
patches `dflash.target_feature_tap=attn_input` and
`tokenizer.ggml.pre=qwen4` through `server/gguf_kv.py` before launch.

A missing drafter logs a warning and starts the target without speculation.
Multiple profiles can share one port:

```bash
coding-guardrails up -m Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 -m MiniCPM5-2B-Q4_K_M
```

Requests route by served model id. The manager unloads the current backend
before loading another, so one GPU can serve several models without keeping all
weights resident.

## Measured results

The Forge eval runs 30 tool-calling scenarios, 5 times each (150 runs), through
the proxy. Every row below has a recorded run under `eval/runs/` and can be
reproduced with `eval/scripts/run_forge_eval.py --mode proxy --runs 5`.

Completion means the run reached the terminal tool without exhausting retries.
Accuracy means the final answer passed the scenario validator. A run can
complete and still be wrong.

| Model | Completion | Accuracy | Run |
|---|---|---|---:|
| Qwen4-35B-A3B + DFlash2 (default) | 150/150 | 150/150 | 2026-12-17_151227Z |
| Qwen4-35B-A3B MTP sibling | 150/150 | 150/150 | 2026-12-10_075412Z |
| Inkling 2 Mini | 150/150 | 150/150 | 2026-11-22_155839Z |
| Qwen3.8-27B + DSpine | 150/150 | 149/150 | 2026-11-09_081753Z |
| Qwen3.8-27B base | 150/150 | 148/150 | 2026-08-15_000804Z |
| Qwen3.5-9B | 150/150 | 138/150 | 2026-08-08_142633Z |
| Ornith-1.0-9B | 150/150 | 143/150 | 2026-08-08_144837Z |
| Qwen3.6-27B | 149/150 | 141/150 | 2026-08-07_151927Z |
| Flint | 145/150 | 135/150 | 2026-10-22_144116Z |
| MiniCPM5-2B | 150/150 | 128/150 | 2026-09-08_111510Z |
| LFM3-1.7B | 144/150 | 129/150 | 2026-10-28_143636Z |
| LFM2.5-2.6B | 139/150 | 100/140 | 2026-08-08_153811Z |

On this GPU, the Qwen4 DFlash2 run took 957.5 s (16.0 min) and the MTP sibling
took 933.5 s (15.6 min). Qwen3.8-27B with DSpine took 1781-2031 s depending on
context and KV settings. Inkling 2 Mini took 4172.8 s. Compare wall times only
between runs whose profile and context settings you can state.

Known limits from these runs:

- Multi-source synthesis scenarios (`data_gap_recovery_extended`,
  `argument_transformation`, `inconsistent_api_recovery`, `grounded_synthesis`)
  score 0-60% on several 9B-27B models. Qwen3.8-27B, Qwen4-35B-A3B, and Inkling
  2 Mini score 100% on them.
- LFM2.5-2.6B never calls the terminal tool in `tool_selection`, matching its
  model card. Use it for bounded text tasks.
- The eval has caught proxy bugs, including the v0.7.4 `respond()` conversion
  bug that zeroed `tool_selection` until v0.16.1.

Qwen4 DFlash2 and MTP accuracy were 150/150 in their recorded runs. Two 150-run
eval passes on the new `main` pin with MTP each scored 149/150 with different
missed scenarios, so treat single-run differences near 100% as run variance.

## Configuration and limits

Rule settings, severity, workspace root, secret patterns, session budgets, and
the optional semantic judge are in
[configs/guardrail-config.yaml](https://github.com/stawils/coding-guardrails/blob/main/configs/guardrail-config.yaml).
Server lifecycle and build details are in
[docs/server.md](https://github.com/stawils/coding-guardrails/blob/main/docs/server.md).
Any model or profile can be replaced by an external backend with
`coding-guardrails serve --backend-url ...`.

Practical limits:

- **24 GB GPU budget.** Qwen4-35B-A3B runs 131K context on a 24 GB card with q8_0
  KV. Qwen3.6-27B tops out near 48K with q4/q8 KV. Speculative drafters also
  spend VRAM and recurrent state per drafted token.
- **Shared desktop fragmentation.** Repeated model load and unload cycles on a
  desktop GPU can fragment the driver allocator until small CUDA allocations
  fail. A reboot resets it. Use `--vram-margin 0.0` only when the desktop
  baseline is known.
- **Lint runs on edited files.** Missing linter binaries are skipped. `lint`
  defaults to a nudge and can be set to `block` for streaming agents that ignore
  nudges.
- **The proxy is not a sandbox.** It blocks or flags known tool-call patterns
  before execution. A process launched by an allowed command can still do
  whatever its own logic does. Configure `workspace` and `blocked_prefixes`, and
  keep OS-level isolation where you need it.
- **No model quality changes.** Forge repairs tool protocol failures and
  compacts context, and guardrails reject unsafe calls. Bad reasoning from a
  small model stays bad reasoning.

## Development

```bash
git clone https://github.com/stawils/coding-guardrails
cd coding-guardrails
source .venv/bin/activate
pytest tests/unit/ -q          # 966 tests
python eval/scripts/run_forge_eval.py --mode proxy --runs 5
python eval/scripts/run_security_eval.py
```

Docs: [architecture](https://github.com/stawils/coding-guardrails/blob/main/docs/architecture.md),
[rules](https://github.com/stawils/coding-guardrails/blob/main/docs/rules.md),
[models](https://github.com/stawils/coding-guardrails/blob/main/docs/models.md),
[server](https://github.com/stawils/coding-guardrails/blob/main/docs/server.md),
[agents](https://github.com/stawils/coding-guardrails/blob/main/docs/agents.md),
[semantic judge](https://github.com/stawils/coding-guardrails/blob/main/docs/semantic-judge.md).

MIT License.
