# Coding Guardrails

An LLM proxy with safety guardrails, built on [Forge](https://github.com/antoinezambelli/forge) (vendored at `.vendors/forge/`).

## Quick Start

```bash
source .venv/bin/activate
pytest tests/unit/ -q          # 887 tests (~26s)
uv pip install -e ".[dev]"     # refresh editable install
```

## Architecture

Two-layer proxy between agent and LLM:

```
Agent → :8081 (our proxy)
          ├── Layer 1: Forge (rescue, validate, retry, thinking capture)
          ├── Layer 2: Coding Guardrails (15 rules)
          └── → :8080 (llama-server / LLM backend)
```

### Request Flow

1. Agent sends OpenAI-compatible request to `:8081`
2. **Preprocessing**: empty user messages fixed, stale assistant text stripped
3. **Tool enforcement**: for real coding agents (bash/read/edit/write tools), inject guidance
4. **Layer 1 (Forge)**: run inference with rescue + retry + thinking capture
5. **Layer 2 (Guardrails)**: check tool calls against 15 rules
6. **Response**: blocked calls return text nudge to agent; allowed calls pass through
7. **Acceptance shaping**: if the model emits an acceptance-report as bare JSON (the F9 prefill makes it emit JSON, but local models drop the fence), the text response is wrapped in the ` ```acceptance-report ` fence Pi's runtime requires; the contract's real criterion id is seeded into the prefill so reports match contracts

### Key Modules

| File | Purpose |
|------|---------|
| `proxy/handler.py` | Request pipeline: preprocessing → L1 → L2 → response |
| `proxy/layer1.py` | Instrumented Forge wrapper with thinking capture |
| `proxy/client.py` | `SafeLlamafileClient` — thinking tokens, max_tokens, acceptance prefill |
| `proxy/acceptance.py` | Wraps bare acceptance-report JSON in the fenced block Pi's runtime parses |
| `proxy/server.py` | Asyncio HTTP server, `/v1/chat/completions` |
| `middleware.py` | Composes all rules, `check()` / `record()` API |
| `cli.py` | `coding-guardrails serve` CLI |
| `rules/` | 15 guardrail rules |

### Guardrail Rules

| Rule | Action | Purpose |
|------|--------|---------|
| `prerequisites` | block | Read-before-edit |
| `path_safety` | block | Path traversal |
| `command_safety` | block | Destructive commands |
| `network` | block | Network access |
| `sensitive_files` | block | Protect sensitive files |
| `secrets` | block/mask | Secret detection |
| `loop_detection` | nudge→block | Repeated identical calls (3 nudge, 5 block) |
| `dup_write` | nudge→block | Identical-content duplicate writes (2 nudge, 3 block) |
| `session_budget` | nudge→block | Per-conversation cap (1000 file ops / 2000 cmds; resets on new conversation) |
| `thoroughness` | nudge | Premature terminal submission |
| `sequencing` | nudge | Test-after-change |
| `tool_resolution` | nudge | Empty/error results |
| `lint` | nudge/block | Multi-language lint on edits (ruff/biome/gofmt) — noticing offload |
| `canary` | block | Context-exfiltration tripwire: unique token planted in system prompt; any tool call echoing it is blocked |
| `input_scanning` | mark | Prompt-injection signatures in inbound message content (indirect injection via tool results spotlighted) |

### Semantic judge (opt-in, default OFF)

A calibrated probability decider (sibling project `~/workspaces/decision-layer`)
consulted by `command_safety` **only after every deterministic pattern missed**.
It exists for novel phrasings of known-dangerous actions — see
`plans/2026-06-15_exfil-vector-investigation.md` (8 accepted bypasses).

- Config: `judge:` block in `configs/guardrail-config.yaml` (`enabled: false` by default).
- Transport: HTTP `POST {url}/v1/decide` to `dlserver :8044`. No model in the proxy process.
- Grading: `p > 0.8` block, `0.5 < p <= 0.8` nudge (block if `graded_blocks: true`).
- Failure: **fail-open** (timeout/error ⇒ allow + `JUDGE unavailable` log). No retries.
- Measured 2026-10-28 on `decider-0.8b`: 21/21 exfil vectors blocked (14 deterministic,
  **7 newly**), 0 regressions, 0/8 curated benign FPs, p50/p95 **26/29ms**.
  Broader dev commands: **3/18 false positives** (`scp`/`rsync` backup, `find -delete`) —
  the judge lacks an authorization dimension, which is why it defaults off.
- Ops: `HF_HUB_OFFLINE=1 TORCHDYNAMO_DISABLE=1 ~/workspaces/decision-layer/scripts/start-dlserver.sh 8044`.
  `TORCHDYNAMO_DISABLE=1` is required on this machine (torch 2.11 dynamo/FX error wedges
  the decider's CUDA-graph capture otherwise).
- Details: `docs/semantic-judge.md`. Validate: `python eval/scripts/run_security_eval.py --exfil-battery`.

## Production Rules

### Block Response Design

When Layer 2 blocks a tool call, the proxy returns a **text response** (not an empty tool call).

**Why**: Returning an empty tool call with the blocked tool name confuses agents — they see a tool call, execute it with empty args, get nothing, and retry the same call. Returning text makes the nudge visible to the agent and the model, providing a clear escape path.

**Loop detection blocks specifically** tell the model: "If the task is done, call respond() with your final answer. Otherwise try a completely different approach." This gives the model an explicit exit instead of vague guidance.

### Tool Enforcement

Only injected for **real coding agents** (requests that include bash/read/edit/write tools). The enforcement says:

> "Respond by calling tools. If the task is complete, call respond(). If unsure, call bash with 'echo ready'."

**Never** say "NEVER respond with plain text" — the model needs to finish tasks. The `respond()` tool is the proper terminal action.

### For eval/workflow requests (no coding tools)

No enforcement, no injection, no modification. The proxy is a transparent pass-through.

### Thinking Capture & Injection

Layer 1 captures thinking tokens from the model's response. On retry (failed validation), the thinking is injected into the retry nudge so the model doesn't re-think from scratch.

**Wire delivery (reasoning flows to the agent):** forge-guardrails >=0.7.5 defaults its
response converters to `reasoning_replay="none"` — thinking captured for observability only,
never delivered to the agent (it looked like "thinking disabled"). Our proxy passes
`--reasoning-replay keep-last` (default): tool-call responses carry the latest thinking in the
`reasoning_content` field. `--reasoning-replay full` restores thinking-as-content; `none` drops
it. Forge floor 0.8.1+ required (`extra_headers` = 0.8.0+, malformed-500 rescue = 0.8.1+).

**Ceiling `<0.10` (since v0.30.1, 2026-12-10):** forge 0.10/0.11 replaced the message
model (`Message` -> `RichMessage`/`ConversationState`) and dropped
`fold_and_serialize` from `forge.core.inference`, both of which Layer 1 imports.
v0.30.0 shipped with `>=0.8.1,<1.0`, CI resolved 0.11.0, and every handler test
died at import with `ImportError: cannot import name 'fold_and_serialize'`.
Porting to the 0.11 surface is a Layer-1 rewrite, not a rename — re-measure before
raising the ceiling.

### Model identity is validated at the boundary

The proxy used to forward whatever `model` string arrived. With a single-model
llama-server the name is ignored, so a typo'd id, a job label, or pi's
double-prefixed `coding-guardrails/coding-guardrails/<id>` all returned **HTTP 200**
— measured 2026-12-10: `model: "totally-bogus-model"` → 200, indistinguishable
from a correct request.

Now `GuardrailProxyServer._resolve_model` maps the request to a served id or the
request fails **before** the queue or the GPU is touched:

- exact served id → accepted;
- the id behind any number of provider prefixes → accepted, rewritten to the
  served id, and logged as `WARNING: model '...' resolved to served id '...'
  (prefix stripped)` — the prefix form is real (pi's subagent tool emits it), so
  it must work, but it must not be silent;
- anything else → **400** `Unknown model '...'. This proxy serves: <ids>`;
- no `model` field → the first served id (OpenAI-shaped clients always send one).

`serve --allow-any-model` restores the old accept-anything behaviour (needed only
by clients that label requests with a job name — the 2026-11-22 Inkling eval did).
Do not reach for it to silence the warning: the warning is the bug report.
`eval/scripts/run_forge_eval.py` now adopts the id from `GET /v1/models` when
`--model` is omitted, so its label and request id track the running proxy on
their own.

Pi-side root cause, for the record: `~/.pi/agent/models.json` entries under the
`coding-guardrails` provider carry ids that already include the provider prefix
(`"id": "coding-guardrails/Qwen4-..."`). Pi composes `provider/id`, so every
model id doubles and the bare id is unresolvable. Correct ids are bare; the
proxy tolerates both while that file stays as it is.

### Usage must survive streaming too

`attach_usage` carried the backend's token counts onto **non-streaming** bodies
and deliberately skipped SSE event lists — where forge's converters hardcode
`usage` to zeros on every chunk. A streaming client therefore saw no usage at
all, even though the proxy buffers the response and has the numbers. That is how
pi's subagent accounting read zeros (`meta.usage` all-zero, measured 2026-12-10).

`attach_usage_to_events` appends the spec-shaped usage chunk — empty `choices`,
usage object, `id`/`model`/`created` copied from the stream — immediately before
`data: [DONE]`, and only when the client asked (`stream_options.include_usage`).
Both paths share one extractor (`_client_usage`), which never invents counts.
Verified live: with the option the last chunk is
`{"object": "chat.completion.chunk", "choices": [], "usage": {...}}`; without it
no `usage` appears; a pi subagent run afterwards recorded `input 7363 / output 320`
instead of zeros.

### Shell-hidden edits and reads are projected, not ignored

An agent that writes with `cat > f <<EOF` and reads with `cat f` never touches the
`write`/`read` tools, so the edit-class rules saw nothing. Measured 2026-11-22: an
Inkling worker wrote both its files by heredoc and **0 of 3 edit-class rules applied**.

`rules/bash_writes.py` (`extract_writes`) and `rules/bash_reads.py` (`extract_reads`)
turn a command into the writes/reads it performs; `middleware` re-checks the writes
against `_EDIT_CLASS_RULES` and records the reads as `read` calls. Recognized shapes:

| kind | shapes | content |
|---|---|---|
| write | `cat > f <<EOF`, `cat <<EOF > f`, `tee f <<EOF` | heredoc body |
| write | `echo/printf ... > f`, `>> f` | literal argument text (`None` if it has `$`, backticks) |
| write | `cmd \| tee f` | `None` (invisible) |
| write | `sed -i ... f`, `sed -i.bak ... f` | `None` — in-place |
| write | `python -c "open('f','w')..."`, `Path('f').write_text(...)` | `None` |
| read | `cat/head/tail/less/more/bat/nl/xxd/od [flags] f`, `sed [-n] 'script' f` | — |

Guards that keep this honest: **heredoc bodies are data, never commands** (a body
line `open('x','w')` projects nothing, and a later heredoc's body never attaches to
an earlier `echo`); globs, `$VAR` and stdin are not named; `sed -i` is a write, never
a read; a `write` projection with invisible content carries `content=None`, which
`dup_write` correctly skips.

`split_shell_commands` splits on unquoted `;` `&` `|` only. This is load-bearing:
an agent writes `sed -i 's/a/b/' f; echo "exit:$?"`, and a naive split yields the
path `f;` — which does not exist, so the write was silently reclassified as a file
*creation* and prerequisites exempted it. Found by a live probe on 2026-12-10, not
by the unit tests; there are now regression tests for the `;`-chained shape and for
a semicolon inside the sed script.

Note on escalation: `PrerequisiteRule.record` resets its violation counter on every
executed call, so a nudged-but-executed edit never accumulates toward the block
threshold — that holds for the `write` tool too. Shell writes are now *seen* (live:
`NUDGE bash(...) | prerequisites - shell write -> /tmp/guardprobe.txt`), and a `cat`
of the same file clears the nudge on the next turn (verified the same way).

`sequencing` joined `_EDIT_CLASS_RULES`, and it now refuses to count a *writing*
shell command as "ran the tests": `bash` is in `suggest_prefixes`, so a heredoc write
used to **clear** a pending test nudge instead of arming one.

Still uncovered by design: writes from programs that compute their own paths
(`python script.py`, `make`, `npm run`). Those are not visible in the command string,
and a false positive would block a legitimate command — a miss costs coverage, a
false positive costs the workflow.

### Nudges vs Blocks

- **Nudge**: advisory — the call proceeds, message is logged. Only visible if the agent's runner supports nudge injection (Forge does for its own evals). For streaming agents (Pi), nudges are silently logged.
- **Block**: hard stop — the call is NOT passed through. The proxy returns a text response to the agent explaining why. This is the only reliable way to change model behavior mid-conversation.

## Running the Proxy

### tmux Sessions

| Session | Purpose | Port |
|---------|---------|------|
| `llm-server` | `llama-server` with model | :8080 |
| `guardrails` | `coding-guardrails serve` | :8081 |

### Fleet L1 usage (managed backend — `cg up` / `cg down` / `cg status`)

For fleet/orchestrated workers, use the managed backend instead of manual tmux sessions:

```bash
# systemd-managed proxy (always-on, lazy GPU backend)
# Unit: ~/.config/systemd/user/coding-guardrails.service (enabled, auto-start)
cg up --vram-margin 0.0   # shared desktop GPU: desktop uses ~3.3 GB baseline
systemctl --user start coding-guardrails.service  # or let systemd handle it
```

Workers point at `http://localhost:8081/v1` via `GUIDA_PROVIDER=coding-guardrails GUIDA_MODEL=Qwen3.5-9B-UD-Q4_K_XL`.
The proxy loads the GPU model lazily on first request and unloads after idle (90s).

**VRAM on shared desktop GPU**: the default 2 GB margin deadlocks when the desktop + other
processes (SearXNG ~0.9 GB, ComfyUI variable) eat into the 24 GB. Use `--vram-margin 0.0`
for shared-GPU systems. The systemd unit bakes this in.

**Stale bytecode caveat**: if guardrail rules block commands that should be safe, flush
`__pycache__` and restart — a stale `.pyc` from a prior install can carry different patterns.

### Manual tmux sessions (development/eval)

```bash
# Session 1: LLM backend (local llama.cpp build, symlinked to build/bin/llama-server)
#   ~/llama.cpp/llama-server -> build/bin/llama-server
#   To rebuild: cd ~/llama.cpp && git pull && cmake -S . -B build -DGGML_CUDA=ON -DLLAMA_CURL=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build -j 24 --target llama-server
LLAMA=~/llama.cpp/llama-server

# Qwen3.8-27B UD-Q3_K_XL (DEFAULT worker — 120K ctx, DSpine draft, best-measured)
#   Released Aug 2026, Apache-2.0, same qwen3_5 hybrid arch as Qwen3.5-9B (48
#   Gated DeltaNet + 16 full-attn layers → cheap KV at long ctx). Native 256K ctx;
#   120K on 24 GB.
#   SPEC DECODING = DSpine (since v0.26.0), not MTP: a 5-layer parallel drafter
#   (arXiv 2609.36173, Tencent Hunyuan) that reads hidden states from target
#   layers 1/16/31/46/61 and drafts a 16-token block with causal code-bridge
#   injection. Rides llama.cpp's `draft-dflash` implementation type. Needs the
#   `dspine` branch of cg's pinned fork (PINNED_REPO in server/version.py).
#   MEASURED 2026-11-09 on this box (RTX 3090 Ti, this quant): short-ctx decode
#   46.3 -> 94.5 tok/s at --spec-draft-n-max 4; 84 tok/s at the production 120K
#   config. Full 150-run Forge eval: 150/150 completion, 149/150 correctness
#   (99%), 33.8 min wall (29.7 min at 98K q8_0 KV) vs 64.1 min without
#   speculation -> 1.89x production / 2.16x at 98K. n-max 4 is the
#   peak here — 15 is the same speed for 1.7 GB less context; 2 and 7 are slower.
#   VRAM: ~17.5 GB incremental @120K q4_0 KV + drafter (20.9 GB on a 3.4 GB
#   desktop); gate = 16.4 (target) + 1.4 (drafter). 128K still fits at n-max 3.
#   This was the systemd default on :8081 until 2026-12-10 (replaced by Qwen4-35B-A3B).
#   VISION: the launcher auto-attaches a sibling mmproj-*.gguf (multimodal),
#   and the proxy captions inbound images → [image: caption] text (Option A:
#   vision through a text-only guardrail pipeline). Verified 2026-08-15 through
#   :8081. Video (hour-scale) is vLLM/SGLang territory — unsupported on llama.cpp.
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-UD-Q3_K_XL.gguf \
  -md ~/models/dspine/Qwen3.8-27B-DSpine-b16-Q4_K_M.gguf \
  -c 120000 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ctk q4_0 -ctv q4_0 \
  --spec-type draft-dflash --spec-draft-n-max 4 --spec-draft-ngl 99 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0 -np 1 -v
#   (MTP is still available as a fallback: --spec-type draft-mtp --spec-draft-n-max 2,
#   but it is ~2x slower than DSpine on this hardware.)

# Inkling 2 Mini (looped MoE — best measured accuracy, 98K ctx on 24 GB)
#   Thinking Machines Lab, released 2026-11-20, Apache-2.0. 26.4B total /
#   3.4B active; the middle 12 of 24 layers run THREE times with shared weights
#   (48 layer applications/token, arch `inkling2_loop`). 8-of-128 experts,
#   hybrid sliding-window + full attention, 1M-native ctx.
#   MEASURED 2026-11-22 (Forge 150 runs, proxy mode): 150/150 completion,
#   150/150 accuracy (100%) in 69.5 min — best accuracy on the harness, but
#   2.05x the wall time of Qwen3.8-27B+DSpine (33.8 min). tool_selection 5/5
#   (Flint scored 40% there). Long-context probe: 10/10 tool calls 2K-98K.
#   PPL 6.73 (-fa off) / 6.76 (-fa on): upstream CUDA-NaN bug #32710 does NOT
#   reproduce here without its `-ncmoe 8`.
#   VRAM: 17.63 GB weights, 20.1-21.0 GB used @32K-163K (q4_0 KV). -ub 128 is
#   load-bearing: at the default ubatch the compute buffer reached ~13.5 GB at
#   128K elsewhere and silently pushed the model onto the CPU.
#   GGUF SOURCE: ggml-org ONLY on this pin. The pin predates upstream #32704,
#   so Unsloth's NVFP4 quants run passes 2-3 unscaled and emit gibberish
#   (PPL ~168) while still loading at full speed.
#   No drafter: Inkling's DSpark draft needs upstream #32218 (open).
#   Manager (preferred): cg server start -m Inkling-2-Mini-IQ4_NL
$LLAMA \
  -m ~/.local/share/coding-guardrails/models/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf \
  -c 98304 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ctk q4_0 -ctv q4_0 -ub 128 -np 1 -v

# Qwen4-35B-A3B UD-IQ3_XXS-dflash2 (DEFAULT since 2026-12-17 — MoE 35B/3B-active,
#   131K ctx, external DFlash2 Q8_0 drafter; pin main b13382 / 6d44fea7e)
#   Apache-2.0 target, released 2026-12-04, arch `qwen4exp`: 40 layers = 10 blocks
#   of 3 Gated DeltaNet + 1 Qwen Sparse Attention; 256 experts (top-8 + shared).
#   Two tables ride inside the target GGUF: a 20B n-gram "engram" (layer 2) and a
#   2B MTP head (unused when DFlash2 is attached). DFlash2 is the RadixArk
#   5-layer block drafter (Q8_0 431 MB, block_size 8, --spec-draft-n-max 7).
#   MEASURED 2026-12-17 (this box, 131072 ctx, q8_0 KV, --lazy-mode on):
#   DFlash2 VRAM 18,600 MiB vs MTP 18,960; warmed 256-token decode ~222 tok/s
#   vs ~142-155 MTP (acceptance 0.575, mean accepted 5.0). Full 150-run Forge
#   eval: 150/150 completion, 150/150 accuracy, 957.5 s — parity, MTP slightly
#   faster on short-turn Forge (933.5 s best). Prefill/tool-call/needle numbers
#   from the MTP sibling (2026-12-09): prefill 1,460-1,840 tok/s; tool call held
#   at 104,649 tokens, needle at 117,641 — no context cliff.
#   CTX MATH: 14.2 MB per 1K tokens at q8_0 (DeltaNet state included) => 131K is
#   ~1.86 GB and ~170K is this quant's ceiling. 262K needs a 2-bit build
#   (UD-IQ2_M, top-1 88.0 vs 89.96) — not downloaded.
#   TEMPLATE TRAPS (measured, now enforced): reasoning_effort "medium" => HTTP 400;
#   nested inside chat_template_kwargs => HTTP 500. handler._sanitize_reasoning_effort
#   hoists it top-level and maps to the profile's declared levels.
#   Two shards: shard 2 IS the engram, both must sit in the same directory.
#   The published DFlash2 GGUF predates b13382 and lacks target_feature_tap;
#   download_drafter verifies sha256 and patches it via server/gguf_kv.py.
coding-guardrails server start -m Qwen4-35B-A3B-UD-IQ3_XXS-dflash2
#   (raw equivalent)
$LLAMA \
  -m ~/.local/share/coding-guardrails/models/Qwen4-35B-A3B-GGUF/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  -c 131072 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ctk q8_0 -ctv q8_0 -np 1 \
  --lazy-mode on -ub 128 \
  -md ~/.local/share/coding-guardrails/models/Qwen4-35B-A3B-DFlash2-GGUF/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
  --spec-type draft-dflash2 --spec-draft-n-max 7 --spec-draft-ngl 99 \
  --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
#   MTP sibling (previous default 2026-12-10 → 2026-12-17):
#   coding-guardrails server start -m Qwen4-35B-A3B-UD-IQ3_XXS
#   raw: same target, replace -md/--spec-* with --spec-type draft-mtp --spec-draft-n-max 2

# Flint UD-Q3_K_XL (fast MoE tier — 39.8B total / 2.5B active, 128K ctx)
#   Recursive Flint, released 2026-10-21, Apache-2.0. 49 layers (2 dense + 47 MoE,
#   256 routed experts, 6/token + shared expert); 35 sliding-window (513) + 14
#   full-attn layers → cheap KV at long ctx. NO MTP tensors (do not pass
#   --spec-type draft-mtp). Needs llama.cpp ≥ d77256999 (LLM_ARCH_FLINT, #30928)
#   — cg's pin was bumped to it on 2026-11-01.
#   MEASURED 2026-11-01 Forge eval (proxy mode, 150 runs): 145/150 completion
#   (96.7%), 135/150 accuracy (90%), 24 min wall (fastest 40B-class run). All
#   compaction_chain + data_gap_* 100%. Weak: tool_selection 40% (answers in
#   prose instead of calling respond() → Forge retry exhaustion),
#   argument_transformation / inconsistent_api_recovery ~60%.
#   VRAM: ~20.0 GB incremental @128K q8_0 KV (22.3 GB used with 2.5 GB desktop
#   baseline); gate 19.9. ~107 tok/s decode.
#   Manager: cg server start -m flint-UD-Q3_K_XL
$LLAMA \
  -m ~/.local/share/coding-guardrails/models/flint-GGUF/flint-UD-Q3_K_XL.gguf \
  -c 131072 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ctk q8_0 -ctv q8_0 -np 1 -v

# Qwen3.5-9B-MTP (previous default — best tool-calling reliability at 9B)
#   Hybrid SSM/Transformer arch (qwen35), 33 layers. MTP = Multi-Token Prediction:
#   `--spec-type draft-mtp` uses the model's built-in MTP head as a draft model for
#   speculative decoding (~1.5-2x faster generation, no separate draft model, no
#   quality loss). Verified working 2026-07-03 on build 9860.
#   The model emits `reasoning_content` by default; add `--reasoning-budget 0` to disable thinking.
#   PORT: backend MUST be :8080 — :8081 is the guardrails proxy and will collide.
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/Qwen3.5-9B-MTP-GGUF/Qwen3.5-9B-UD-Q4_K_XL.gguf \
  -c 32768 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto --spec-type draft-mtp -np 1 -v
#   Tune up: raise -c toward 200000 (max) for long context, --spec-draft-n-max 5 for more speed.

# Qwen3.6-27B UD-Q4_K_XL (48K ctx q8_0 KV — MAX RELIABLE, profile-driven)
#   Has a cg model profile (Qwen3.6-27B-UD-Q4_K_XL): 48K ctx, q8_0 KV, -ub 256, no MTP.
#   cg server start -m Qwen3.6-27B-UD-Q4_K_XL
#   Raw equivalent:
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-UD-Q4_K_XL.gguf \
  -c 49152 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ub 256 -ctk q8_0 -ctv q8_0 -np 1 -v

# Qwen3.6-27B UD-Q3_K_XL (49K ctx max, needs 24+ GB free VRAM — not profile-registered)
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/Qwen3.6-27B-MTP-GGUF/Qwen3.6-27B-UD-Q3_K_XL.gguf \
  -c 81920 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -v

# Gemma 4 12B Unified UD-Q4_K_XL (256K ctx, ~8 GB VRAM)
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/gemma-4-12b-it-GGUF/gemma-4-12b-it-UD-Q4_K_XL.gguf \
  -c 256000 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -np 1 -v

# Gemma 4 26B A4B QAT UD-Q4_K_XL (200K ctx, ~20 GB VRAM)
#   MoE: 25.2B total / 3.8B active. q8_0 KV cache required for 200K to fit 24 GB.
#   Use ONLY the Unsloth QAT GGUF — naive Q4_0 loses 15.4pp accuracy.
#   Highest raw capability, but Qwen3.5-9B is the default (better tool-calling).
$LLAMA \
  -m ~/.cache/lm-studio/models/unsloth/gemma-4-26B-A4B-it-qat-GGUF/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf \
  -c 200000 -ngl 99 --host 127.0.0.1 --port 8080 \
  --jinja --flash-attn auto -ctk q8_0 -ctv q8_0 \
  --temp 1.0 --top-p 0.95 --top-k 64 -np 1 -v

# Ornith-1.0-9B Q8_0 (200K ctx, ~18 GB VRAM)
#   DeepReinforce RL post-train on Qwen3.5-9B — same qwen3_5 hybrid attn arch.
#   Reasoning model (<think>...</think> + reasoning_content). NO MTP tensors.
#   Re-eval 2026-08-08 (v0.16.1): 150/150 completion (100%), 143/150 accuracy (95%) = top
#   accuracy. The old "93% parity" + "prefers prose" notes were the v0.7.4 respond() bug.
#   Use cg's own cache + cg server start.
coding-guardrails server start -m Ornith-1.0-9B-Q8_0 --ctx 200000
#   (equivalent raw llama-server: --temp 0.6 --top-p 0.95 --top-k 20 -np 1, NO --spec-type draft-mtp)

# LFM2.5-2.6B BF16 (128K ctx, ~9 GB VRAM — max precision, ~114 tok/s)
#   Liquid AI edge model, lfm2 arch, pure reasoning model. NO MTP tensors.
#   Re-eval 2026-08-08 (v0.16.1): 139/150 completion (92.7%), 100/140 correctness (71%).
#   tool_selection 0/10 + 0% data-heavy are GENUINE (never calls respond()) — the card's
#   "not recommended for agentic coding / knowledge-heavy tasks" held up.
#   Fine for bounded/structured tasks.
coding-guardrails server start -m LFM2.5-2.6B-BF16
#   (equivalent raw llama-server: --temp 0.1 --top-k 50 --repeat-penalty 1.1 -np 1)

# MiniCPM5-2B Q4_K_M (DEFAULT tiny/edge tier — 131K ctx, ~3 GB VRAM, ~182 tok/s)
#   OpenBMB, Apache-2.0, 1.56 GB, standard Llama arch (42 layers, GQA 16Q/2KV) — boots on the
#   2026-07 llama.cpp build (no custom kernels; generic OpenAI tool calls work without a
#   minicpm5 parser). Reasoning model (reasoning_content captured; thinks long — give
#   max_tokens real headroom).
#   Full 150-run proxy Forge eval 2026-09-08 (v0.20.0): 150/150 completion (100%), 128/150
#   accuracy (85%). REPLACES LFM2.5-2.6B as the tiny tier: tool_selection 5/5 + stateful 5/5
#   (LFM2.5 0/5 — never calls respond()), data_gap_recovery_extended 100% (LFM2.5 0%), all
#   compaction_chain 100%. Remaining weak spots: argument_transformation 0-20%,
#   inconsistent_api_recovery 40% (small-model data-heavy ceiling; Qwen3.8-27B does 100%).
#   Card sampling temp 1.0 / top_p 0.95. No MTP tensors (DSpark spec-decoder is a separate repo).
coding-guardrails server start -m MiniCPM5-2B-Q4_K_M
#   (equivalent raw llama-server: -c 131072 --temp 1.0 --top-p 0.95 -np 1 --jinja)

# LFM3-1.7B Q8_0 (long-context tiny tier — 256K ctx, ~4.5 GB VRAM, ~150 tok/s)
#   Liquid AI, released 2026-10-21+, LFM Open License v1.0. Tri-hybrid arch (24 layers:
#   13 gated short-conv + 5 sliding-window + 6 global attn) → only 6 layers hold KV, so the
#   FULL 256K context costs ~4.5 GB total. Requires llama.cpp >= b11960 (`lfm3` arch); cg's
#   pin 39febd2ad has it, older builds reject the GGUF.
#   Full 150-run proxy Forge eval 2026-10-28 (v0.24.0): 144/150 completion (96%), 129/150
#   accuracy (86%), 24 min wall. Ties MiniCPM5-2B on accuracy at 2/3 the params and 2x ctx,
#   but ~2x the wall time. Wins where MiniCPM5 is weak: inconsistent_api_recovery 100/100
#   (vs 40/80), conditional_routing 100/100 (vs 60/100). Loses error_recovery (60/60 vs
#   100/80), grounded_synthesis (60/20 vs 60/80). 4 of the 6 misses are ONE quirk: after a
#   tool raises TypeError, string args come back double-quoted ("0010" -> "\"0010\"").
#   Card caveat (confirmed): not recommended for agentic coding. Use it for long-context
#   tiny-tier work, not as a coding worker. Card sampling: temp 0.1, top_k 50, rp 1.1.
coding-guardrails server start -m LFM3-1.7B-Q8_0
#   (equivalent raw llama-server: -c 262144 -ctk q8_0 -ctv q8_0 -np 1 --jinja
#    --temp 0.1 --top-k 50 --repeat-penalty 1.1)

# Session 2: Guardrails proxy (with config for increased budgets)
source .venv/bin/activate
coding-guardrails serve \
  --backend-url http://localhost:8080 \
  --model <model-name> \
  --port 8081 \
  --config configs/guardrail-config.yaml \
  -v

# No workspace session needed — use Pi subagents for delegation:
#   subagent({ agent: "worker", model: "coding-guardrails/<model>", ... })
```

### Notes

- **Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 (DEFAULT since 2026-12-17)**: the Qwen4 target
  (MoE 35B total / 3B active, Apache-2.0, arch `qwen4exp`, 131072 ctx at q8_0 KV) plus
  the RadixArk 5-layer DFlash2 drafter (Q8_0 431 MB, block_size 8, `--spec-draft-n-max 7`).
  Needs main pin ≥ `6d44fea7e` (b13382 tap fix); uses `server/gguf_kv.py` to patch the
  published GGUF's missing `dflash.target_feature_tap=attn_input` (and
  `tokenizer.ggml.pre=qwen4`) after sha256 verification; without it acceptance falls to
  0.372. Measured 18,600 MiB process VRAM vs 18,960 MTP; warmed 256-token decode ~222 vs
  ~142-155 tok/s (acceptance 0.575, mean accepted 5.0). Full 150-run Forge eval:
  **150/150 completion, 150/150 accuracy in 957.5 s** (`eval/runs/2026-12-17_151227Z`) —
  parity with MTP, which is slightly faster on the short-turn Forge workflow. It is
  `cg up`'s default model, systemd runs it on :8081, and `list_profiles()` puts it first.
  Two target shards (17.21 GB weights + 11.52 GB engram) must sit in one directory;
  `--lazy-mode on` keeps the engram off the GPU (host RSS ~11.8 GB).
  `reasoning_efforts=("off","low","high","xhigh")` — the template 400s on "medium" and
  500s if the value is nested in `chat_template_kwargs`, both normalized by
  `handler._sanitize_reasoning_effort`.
- **Qwen4-35B-A3B-UD-IQ3_XXS (MTP sibling, previous default 2026-12-10 → 2026-12-17)**:
  same target without the external drafter; MTP head inside the GGUF; 150/150 / 150/150
  in 933.5 s (`2026-12-10_075412Z`). Use it when no drafter download is wanted or for
  the best Forge-suite wall time; profile and source unchanged.
- **Qwen3.8-27B-pi-adapted (previous default, 2026-11-19 → 2026-12-10)**: a 319 MB F16 LoRA
  (`harness-hub/Qwen3.8-27B-pi-adapted-GGUF`) over the UD-Q3_K_XL base, RL-trained (AsyncGRPO,
  LoRA r=32 all-linear) *inside* unmodified pi. Card: SWE-bench Pro hard-51 39.2% -> 64.7%,
  Terminal-Bench 2.1 39.5% -> 55.8%, turns per solved task 23 vs 59 (the earlier
  "29.4% -> 62.7%" was retracted by the authors — nine rollouts died on a dead tunnel).
  `coding-guardrails server start -m Qwen3.8-27B-pi-adapted`. It composes with the DSpine
  drafter (verified 2026-11-19: adapter scale 1.0 AND draft-dflash n_max=4 in one process;
  acceptance 0.58-0.80) at ~12% decode cost (60-63 vs 70.6 tok/s). ctx **160000** with
  q4_0 KV = 21,068 MiB used / ~1.4-1.5 GB free (192K boots but leaves 704 MiB — too tight
  on a shared desktop; ~26 KB per context token). `context_budget=120000` because the base
  model's tool-call cliff does not reproduce on this adapter (24/24 to 98K, see below).
  Thinking is ON (`--reasoning auto`); the `-nothink` sibling pins `--reasoning off`, the
  mode it was trained and benchmarked in — that buys ~4.5x fewer tokens but costs ~10 points
  on SWE-bench Pro hard-51. Caveat: trained on BF16, we run Q3_K_XL, so card numbers are
  directional only. Logprobs are unavailable while the drafter is on.
- **LoRA plumbing**: `ModelProfile.lora` -> `LORAS` in `server/sources.py` -> `--lora` in
  `server/launcher.py` (`_lora_argv`) -> `download_lora` in `server/download.py`. A missing
  adapter WARNS loudly ("serving the BASE model, WITHOUT the adapter") and boots anyway,
  same policy as a missing drafter. An adapted profile reuses its base profile's GGUF — its
  `SOURCES` entry points at the same file, so only the adapter is downloaded.
- **llama-server build flavors (since 2026-12-09)**: cg builds **two** llama.cpp trees, because one
  model class needs a patch that is not upstream. `server/version.py` `BUILDS` holds them, and
  `ModelProfile.llama_build` names the one a profile needs:
  - `main` → `~/.local/share/coding-guardrails/llama.cpp`, ggml-org master at the **Qwen4 merge
    (#33626, `74e7f44650`, 2026-12-03)**. Stock upstream: Qwen4 `qwen4exp`, Inkling 2 Mini
    (incl. the #32704 NVFP4 fix), Flint, LFM3, Gemma 4, Qwen3.5/3.6. Default for every profile.
  - `dspine` → `~/.local/share/coding-guardrails/llama.cpp-dspine`, the Ajay9o9 fork (master
    2026-11-21 + the DSpine commit, `4703b7d6`). **Required by the Qwen3.8-27B profiles**
    (`--spec-type draft-dflash` is fork-only; upstream PR #31941 still open). Predates Qwen4.
  `cg server build` builds **every** flavor; `--flavor X` builds one. `cg server start -m <profile>`
  resolves the flavor itself and hard-errors (`cg server build --flavor dspine`) instead of silently
  starting a binary that cannot load the model. `cg server status` prints one row per flavor
  (pinned / checked out / pin match / binary). Delete the `dspine` flavor the day #31941 merges.
  ⚠️ **Bare PATH builds**: `_detect_cuda()` accepts `/usr/local/cuda` as a toolkit, but a systemd
  unit / CI runner does not have `/usr/local/cuda/bin` on PATH, so CMake then dies with
  "No CMAKE_CUDA_COMPILER could be found". `build()` resolves nvcc itself and passes
  `-DCMAKE_CUDA_COMPILER` + `CUDACXX`; if you launch a build by hand outside a login shell, do the same.
  ⚠️ **Never `mv` a built tree**: llama.cpp's build-tree binaries carry an **absolute** RUNPATH
  (`/…/llama.cpp/build/bin`), so relocating the directory silently breaks `llama-server` with
  `error while loading shared libraries: libllama-server-impl.so`. Move the tree, then rebuild.
- **Qwen4-35B-A3B (added 2026-12-09)**: profile `Qwen4-35B-A3B-UD-IQ3_XXS`, built on the
  **`main`** flavor (qwen4exp landed upstream in #33626; the DSpine fork predates it). Unsloth UD
  is the source to use: it is the only family shipping the **MTP head inside every quant** and the
  **engram as a separable shard**, and ggml-org's own Q4_K_M is measurably worse (KLD 0.1252 vs
  0.0532, top-token 87.9% vs 91.8%). Quant ladder on 24 GB: IQ3_XXS (17.21 GB weights, 131K ctx,
  measured here) > IQ4_XS (20.5 GB, better fidelity but needs `--n-cpu-moe`) > IQ2_M (15.1 GB, the
  262K rung, top-1 88.0). Never load the projector/engram into VRAM by hand: `--lazy-mode on` keeps
  the 11.5 GB engram on disk (it shows as ~11.8 GB host RSS), and cg auto-attaches `mmproj-*.gguf`
  if one sits next to the model.
- **llama-server**: use the local `~/llama.cpp/llama-server` (a symlink to `build/bin/llama-server`) for scratch experiments. The historical single-pin story (2026-11-09: pin `d493f84` from the DSpine fork) now lives in `main`/`dspine` as described above and is built from the pin in `server/version.py` — **bumped 2026-11-09 to `d493f84` (llama.cpp 0.9.0-dev) from the DSpine fork** (`PINNED_REPO = github.com/Ajay9o9/llama.cpp`, branch `dspine`; was `39febd2ad` upstream). The fork commit is `dflash : add DSpine draft model support` on top of upstream master, so everything the old pin carried (Gemma 4 tool-call fix, Flint `LLM_ARCH_FLINT`, LFM3 tri-hybrid, Qwen3.5/3.6/3.8, Ornith, LFM2.5, MiniCPM5) is still in. `build.py` re-points the checkout's `origin` every run, so a checkout cloned from ggml-org follows the pin to the fork with no manual git work. Rebuild: `coding-guardrails server build` (CUDA auto-detected; the CLI's shallow `git fetch <sha>` can fail with `early EOF` — retry, and clear any stale `.git/shallow.lock` left by a killed run). The 2026-11-09 rebuild was verified end-to-end: `cg server start -m Qwen3.8-27B-UD-Q3_K_XL` boots with `-md` + `--spec-type draft-dflash --spec-draft-n-max 4`, and a 150-run Forge eval through :8081 scored 150/150 completion / 149/150 correctness in 29.7 min. Switch `PINNED_REPO` back to ggml-org once DSpine lands upstream.
- **PORTS**: llama-server backend = `:8080`, guardrails proxy = `:8081`. Never run llama-server on `:8081` (collides with the proxy).
- **Qwen3.5-MTP `missing tensor 'blk.32.ssm_conv1d.weight'` error** = an OLD llama.cpp build (build 8276-era). The GGUF is correct (33 layers; blk.32 is an attention layer, not SSM). Build ≥ `5a6a0dd` reads the real layout and loads fine. If this recurs, the culprit is a stale binary on PATH / a vendored checkout, not the file.
- Qwen3.6-27B: max reliable ctx on the 24 GB card is **48K with q8_0 KV** (UD-Q4_K_XL). 56K+ needs a
  single KV block >1.79 GB that the fragmented driver allocator can't provide; 32K f16 KV (2.05 GB block)
  and MTP spec decoding hit the same wall. Q3_K_XL fits ~49K. If small `cudaMalloc failed` errors appear
  at boot, the driver's VA space is fragmented — reboot clears it (56K-64K loads again in a fresh state).
  ⚠️ **Terminal-tool note (fixed v0.16.1):** the proxy ate respond() calls for agents that
  declared a respond tool (v0.7.4 regression) — tool_selection scored 0/5 for every model
  since. Fixed: declared respond tools pass through. Qwen3.6-27B tool_selection: 0/5 → **5/5**.
  Full Forge 30-scenario eval 2026-08-07 (v0.16.1): **149/150 (99.3%) completion, 141/150 (94%)
  accuracy** — data_gap_recovery_extended the only weak spot (40%/0% acc).
- **Gemma 4 12B Unified**: Dense 12B, 256K ctx, encoder-free multimodal (text+image+audio). Only ~8 GB VRAM at Q4 — massive headroom on 24 GB cards. **No MTP yet** (llama.cpp issue #22747). Sampling: temp=1.0, top_k=64, top_p=0.95.
- **Gemma 4 26B A4B QAT**: MoE (25.2B total / 3.8B active), native 256K ctx (run at 200K). ~14.25 GB weights, **~20 GB VRAM at 200K** with q8_0 KV cache — needs `-ctk q8_0 -ctv q8_0`. Sliding-window attention (5 global of 30 layers) keeps the KV cache tiny. Highest capability (88.3% AIME, 77.1% LiveCodeBench). **No MTP.** Use the **Unsloth UD-Q4_K_XL** QAT GGUF only — naive Q4_0 loses 15.4pp top-1.
- `SafeLlamafileClient` needs `gguf_path` (stem = model name): use `/tmp/<model-name>.gguf`
- **Tool-call cliff is MODEL-SPECIFIC — do not generalise it.** Measured 2026-08-31 on the
  *base* Qwen3.8-27B: tool-calling collapses to prose at ~20-27K prompt tokens through the
  proxy (solid <~11K, flaky 13-19K regardless of temperature). The serving ContextManager
  budgets min(profile_ctx, profile.context_budget or `--context-budget`), default 12000, so
  the base profile's `context_budget` stays 12000 and TieredCompact fires at ~75% (~9K).
  **RE-PROBED 2026-11-19 on the pi-adapted LoRA (`Qwen3.8-27B-pi-adapted`): the cliff does
  NOT reproduce** — 24/24 tool calls at 16K/24K/32K/49K/65K/98K prompt tokens backend-direct,
  19/20 through the proxy at `--context-budget 120000` (the single miss uncorrelated with
  length; 98K clean). That profile therefore ships `context_budget=120000`
  (TieredCompact at ~90K). Long-horizon *quality* at 90K is still unmeasured — the probe
  only proves the model does not fall back to prose. Probe: eval/scripts/probe_longctx.py.
  **Qwen4-35B-A3B (default since 2026-12-17 as DFlash2; MTP sibling since 2026-12-10)**
  holds tool calls at 104,649 prompt tokens and
  retrieves a needle at 117,641 (2026-12-09), so its profile ships `context_budget=110000`
  (TieredCompact ~82K). Same caveat: shape and retrieval are proved, quality at 100K is not.
- `recommended_sampling=False` — model not in Forge's registry
- any md file writing should be in gitignored plans/ folder.
- use one subagent at a time , no parallel agents.

## Testing

```bash
pytest tests/unit/ -q              # All 887 tests
pytest tests/unit/ -q -k "loop"    # Specific rule
```

All 887 tests must pass before committing.

## Eval

```bash
# Full Forge 30-scenario benchmark (proxy mode)
python eval/scripts/run_forge_eval.py --mode proxy --runs 5

# Direct vs proxy comparison
python eval/scripts/run_forge_eval.py --mode both --runs 5

# Specific scenarios
python eval/scripts/run_forge_eval.py --mode proxy --scenario data_gap_recovery_extended

# Layer 2 guardrails
python eval/scripts/run_layer2_eval.py

# Adversarial security suite (attack scenarios + benign false-positive checks,
# deterministic — no LLM, sub-second, CI-able)
python eval/scripts/run_security_eval.py

# Semantic-judge validation: 21 exfil vectors, deterministic vs judge-on,
# latency, curated benign controls + developer-FP profile (needs dlserver)
python eval/scripts/run_security_eval.py --exfil-battery -v \
  --judge-url http://127.0.0.1:8045 --judge-engine decider-0.8b --judge-timeout-ms 2000
```

Results go to `eval/runs/<timestamp>/` (gitignored).

**Best result: 150/150 completion (100%) AND 150/150 accuracy (100%)** — **Qwen4-35B-A3B
(DFlash2 default since 2026-12-17: 957.5 s / 16.0 min; MTP sibling: 933.5 s / 15.6 min,
2026-12-10)**: every one of the 30 scenarios 5/5, at 3-bit, 131K ctx. The MTP run is the
fastest on record — 2.18x faster than Qwen3.8-27B+DSpine (2030.7 s, 149/150) and 4.47x
faster than the previous perfect run; DFlash2 hits the same 150/150 with ~1.4-1.5x
warmer long-decode speed and slightly lower VRAM. The proxy needed exactly one
change to serve it (the reasoning_effort guard), which is the strongest evidence yet that the
harness, not the model, is what was flaky on older models.** Inkling 2 Mini also scored 150/150
(26.4B/3.4B-active looped MoE) on 2026-11-22, 69.5 min wall (4172.8s), every one of the 30
scenarios 5/5. It is the slowest full run on record — 1.83x the 2026-08-15 Qwen3.8-27B
baseline (37.9 min) and 2.05x Qwen3.8-27B+DSpine (33.8 min) — and it holds tool-calling to
98K ctx (10/10) where base Qwen3.8-27B fell back to prose at ~20-27K. See docs/models.md
— Inkling 2 Mini, and its wall-time table for the baseline caveat.

Previous bests — **150/150 completion (100%)** on Forge 30-scenario eval (Qwen3.5-9B + Ornith,
re-eval 2026-08-08 under v0.16.1 — the old "93% (140/150)" included the v0.7.4 respond() bug
that zeroed tool_selection for every model). Qwen3.6-27B: 149/150 (99.3%); LFM2.5: 139/150
(92.7%). Accuracy: Ornith 95%, Qwen3.6-27B 94%, Qwen3.5-9B 92%, LFM2.5 71%.
**Qwen3.8-27B + DSpine (v0.26.0 default; v0.27.0 adds the pi LoRA on top): 150/150 completion, 149/150 correctness (99%),
33.8 min wall on the shipped profile (120K ctx, q4_0 KV, managed proxy) / 29.7 min at 98K
q8_0 KV** — the same-day control without the drafter takes 64.1 min
(150/150, 146/150), so DSpine is **1.89x against its own control**, 2.16x at 98K,
at no accuracy cost.
⚠️ **Do not compare that 1.89x across dates.** The 2026-08-15 un-drafted run of the
same model took **37.9 min** (2276.9s), i.e. the un-drafted baseline itself is 1.69x
slower by 11-09 — with identical iteration counts, so it is per-turn cost (prompt
length / context budget / KV type), not retries. `run.json` does not record ctx,
context_budget or boot flags, so the cause is **unattributed**; only compare runs whose
profile you can state. Wall-time table with run IDs: docs/models.md.
**MiniCPM5-2B (added v0.20.0 as the tiny tier): 150/150 (100%) completion, 128/150 (85%) accuracy**
— tool_selection 5/5 (+stateful) and data_gap_recovery_extended 100% fix LFM2.5's genuine gaps;
only argument_transformation (0-20%) and inconsistent_api_recovery (40%) stay weak.
**Flint (added v0.23.0 as the fast MoE tier): 145/150 (96.7%) completion, 135/150 (90%)
accuracy, 24 min wall** — the fastest 40B-class run; all compaction_chain + data_gap_*
100%, but tool_selection 40% (prose instead of respond()) and argument_transformation
~40-60%.
**LFM3-1.7B (added v0.24.0 as the long-context tiny tier): 144/150 (96%) completion,
129/150 (86%) accuracy, 24 min wall** — ties MiniCPM5-2B on accuracy at 2/3 the params with
2x the context (256K @ ~4.5 GB), but ~2x the wall time and worse completion; 4 of its 6
misses are a retry-context double-quoting quirk on string args, not reasoning.

**Eval-harness sync (2026-09-08, v0.20.1):** the vendored `tests/eval` harness was 49 commits
stale (v0.7.0-era); its `CountingClientWrapper` lacked the `passthrough`/`inbound_anthropic_body`/
`raw_openai_tools` kwargs forge now passes → TypeError blocked ALL evals (direct + proxy). Upstream
forge fixed it (upstream main == installed 0.9.5). Resolution: `.vendors/forge/tests/eval/` synced
from forge upstream (hack removed — fix built in) and `eval/scripts/run_forge_eval.py` updated to
the 0.9.5 field names (`completeness`→`completed`, `accuracy`→`correct`, `validate_error`→
`validation_error`, `completed_runs`/`total_runs`/`correctness_rate`→`completed_count`/
`attempted_count`/`score`). `.vendors/forge` is a NESTED git repo the outer project tracks 0 of its
files — re-sync `tests/eval` from forge upstream after any vendor refresh.

## Development Guidelines

- **Do NOT hack Forge source** — extend via public API, subclassing, wrapping
- All 887 unit tests must pass
- No hardcoded scenario-specific logic
- Block responses must return **text**, not empty tool calls
- Enforcement prompts must mention `respond()` as the exit tool
- No injection/modification for non-coding-agent requests

## Versioning & Releases

SemVer: `MAJOR.MINOR.PATCH`

- **PATCH**: Bug fixes, no new features
- **MINOR**: New features, new rules, new model profiles, backward-compatible
- **MAJOR**: Breaking API changes

### Full Release Process

Every release follows these steps **in order**. Do not skip any step.

#### 1. Bump version

```bash
# Edit pyproject.toml — change version to the new number
# PATCH example: 0.9.0 → 0.9.1 (bug fix)
# MINOR example: 0.9.1 → 0.10.0 (new feature/model)
# MAJOR example: 0.10.0 → 1.0.0 (breaking change)
```

#### 2. Run tests

```bash
source .venv/bin/activate
pytest tests/unit/ -q          # All 887 tests MUST pass
```

If any test fails → **stop**, fix, re-run. Do not proceed.

#### 3. Update docs

Update `CLAUDE.md` and `docs/models.md` if the change affects:
- Model profiles
- Boot commands
- Running instructions
- Test counts

#### 4. Stage and commit

```bash
git add pyproject.toml src/ docs/ CLAUDE.md  # only changed files
git commit -m "vX.Y.Z: short description"
```

Commit message format: `vX.Y.Z: description` (imperative mood).

#### 5. Push to main

```bash
git push origin main
```

Verify push succeeded. This triggers CI (test + lint) but does NOT publish.

#### 6. Tag the release

```bash
git tag vX.Y.Z
git push origin vX.Y.Z
```

This triggers the full CI pipeline: test → build → verify CLI → **publish to PyPI**.

#### 7. Verify CI passed

```bash
gh run list --limit 3
gh run view <run-id>   # all 3 jobs green: test, build, publish-pypi
```

Wait for all jobs to show ✅. If anything fails → fix, bump PATCH, restart from step 1.

#### 8. Create GitHub Release

**GitHub Releases are NOT automatic.** CI publishes to PyPI, but the Releases page
needs a manual step. Without this, the GitHub Releases tab shows stale versions.

```bash
gh release create vX.Y.Z \
  --title "vX.Y.Z" \
  --notes "## What's New

- Change 1
- Change 2

### Full Changelog
https://github.com/stawils/coding-guardrails/compare/vPREV...vX.Y.Z"
```

#### 9. Refresh local install

```bash
uv pip install -e ".[dev]"
coding-guardrails --version    # verify it matches vX.Y.Z
```

### Quick Reference (copy-paste)

```bash
# Replace X.Y.Z and PREV with actual versions
VERSION=X.Y.Z PREV=X.PREV.Z
source .venv/bin/activate
pytest tests/unit/ -q
git add -A && git commit -m "v${VERSION}: description"
git push origin main
git tag v${VERSION} && git push origin v${VERSION}
# Wait for CI...
gh run list --limit 1  # confirm green
gh release create v${VERSION} --title "v${VERSION}" --notes "## What's New\n\n- Description\n\n### Full Changelog\nhttps://github.com/stawils/coding-guardrails/compare/v${PREV}...v${VERSION}"
uv pip install -e ".[dev]" && coding-guardrails --version
```

### CI Pipeline

- **Push to `main`**: tests + lint (no publish)
- **Tag `v*`**: test → build → verify CLI → publish to PyPI (trusted publishing, no tokens)
- **GitHub Release**: manual step via `gh release create` (PyPI is automatic, GitHub Releases is not)

### Common Mistakes

| Mistake | Result | Fix |
|---------|--------|-----|
| Committing but not pushing | Tags point to unreachable commits | Always `git push origin main` BEFORE tagging |
| Tagging without pushing main first | CI can't find the commit | Push main first, then tag |
| Forgetting `gh release create` | GitHub Releases page shows old version | Always create the release after CI passes |
| Skipping tests | Broken release on PyPI | Never skip step 2 |
