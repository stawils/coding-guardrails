# Session History

## 2026-12-17 — v0.31.0: Qwen4 DFlash2 default; pin main b13382; model guard, streaming usage, shell read/write projection

- **Default switched to `Qwen4-35B-A3B-UD-IQ3_XXS-dflash2`** in `cg up`/`cg serve`
  (`cli.py` fallback) and `list_profiles()` ordering; systemd unit and pi's
  `models.json`/`settings.json` now point at it. MTP sibling `Qwen4-35B-A3B-UD-IQ3_XXS`
  remains available.
- **llama.cpp `main` pin bumped** `74e7f44650` → **`6d44fea7e`** (`b13382`, Qwen4-35B-A3B
  DFlash2 `target_feature_tap` fix, #33695); 413 commits of upstream qwen4exp/model fixes.
  Build gotcha documented: a CMake cache reset can drop `-DGGML_CUDA=ON`; rebuild once more
  and verify `GGML_CUDA:BOOL=ON` (and no "no usable GPU found" in the server log).
- **New drafter plumbing**: `DRAFTERS["Qwen4-35B-A3B-DFlash2-Q8_0"]` (foobarbif Q8_0,
  sha256 `1e439e77…`, RadixArk weights, Apache-2.0) + sibling profile. Added
  stdlib `server/gguf_kv.py` metadata patcher; `download_drafter` verifies sha256 and
  adds the missing `dflash.target_feature_tap=attn_input` + `tokenizer.ggml.pre=qwen4`.
  Without the tap, acceptance drops 0.575 → 0.372 (~222 → ~157 tok/s).
- **Measured 2026-12-17**: RTX 3090 Ti, 131K q8_0 KV — process VRAM 18,600 MiB DFlash2
  vs 18,960 MiB MTP; warmed 256-token code prompt ~222 tok/s vs ~142-155 MTP (acceptance
  0.575, mean accepted 5.0). Full 150-run Forge eval: **150/150 completion, 150/150
  accuracy, 957.5 s** (MTP runs on the new pin: 149/150 twice, 862.4/922.5 s; old MTP
  baseline 150/150 in 933.5 s).
- **Carried in this release** (pre-existing tested working-tree work): strict model-id
  validation in the proxy (`--allow-any-model` escape hatch), streaming usage chunks,
  shell-hidden read/write projection (`rules/bash_reads.py`, `bash_writes.py`),
  sequencing edit-class membership, and their tests + CLAUDE docs.
- Full suite: **966 passed**; ruff clean. README rewritten for PyPI/GitHub with
  current defaults, rules, model matrix, eval table, and operational limits.

## 2026-12-10 — v0.30.1: pin `forge-guardrails<0.10` (v0.30.0's CI resolved 0.11.0)

- v0.30.0's tag CI run failed in 17 s: `uv pip install` resolved
  **forge-guardrails 0.11.0**, which replaced `Message` with
  `RichMessage`/`ConversationState` and dropped `fold_and_serialize` from
  `forge.core.inference`. Layer 1 imports both, so 14 test modules errored at
  collection. The publish job never ran — 0.30.0 is not on PyPI.
- Fix: ceiling `>=0.8.1,<1.0` → `>=0.8.1,<0.10` in `pyproject.toml`, `uv lock`
  refreshed (0.7.3 → 0.9.5 in the lock, plus hypothesis/sortedcontainers/tomli-w).
- Verified in a **fresh venv** (the CI path, not the dev venv): resolves
  forge 0.9.5, `887 passed in 25.33s`.
- Not fixed, deliberately: migrating to the 0.10/0.11 message model is a Layer-1
  rewrite and would invalidate every measured eval. Raise the ceiling only with
  a re-measure.

## 2026-12-10 — v0.30.0: Qwen4-35B-A3B becomes the default; 150/150 at 3-bit in 15.6 min

- **New profile `Qwen4-35B-A3B-UD-IQ3_XXS`** — MoE 35B total / 3B active (Apache-2.0,
  arch `qwen4exp`): 10 blocks of 3 Gated DeltaNet + 1 Qwen Sparse Attention, 256 experts
  top-8 + shared. A 20B n-gram "engram" (`per_layer_token_embd`) and a 2B MTP head ride
  inside the GGUF, so speculative decoding needs **no drafter file**. Two shards
  (17.21 GB weights + 11.52 GB engram) must live in the same directory.
- **Multi-file GGUF support** in `server/sources.py` / `server/download.py`
  (`extra_files`, `all_files()`, `basename`), and `models/registry.py` now matches
  `find_model` on basename — a repo-relative path never matched `rglob`.
- **`reasoning_effort` guard** in `proxy/handler.py`: a profile declares
  `reasoning_efforts`; a value nested in `chat_template_kwargs` is hoisted to the top
  level and `medium` is mapped to `high`. Qwen4's template 400s on `medium` and 500s on
  the nested form — both were fatal before this.
- **Default switched** from `Qwen3.8-27B-pi-adapted` to `Qwen4-35B-A3B-UD-IQ3_XXS` in
  `cg up`/`cg serve` (the `cli.py` fallback) and `list_profiles()` ordering. The systemd
  unit now starts Qwen4. pi's `models.json` advertises it and `settings.json`
  `enabledModels` lists it.
- **Measured 2026-12-09/10 on this box** (RTX 3090 Ti, 131072 ctx, q8_0 KV,
  `--lazy-mode on`): boot 30 s; device 16.9 GB model + 1.86 GB context + 0.37 GB compute
  (21,812 MiB used, 17.77 GiB incremental); decode 86 tok/s MTP-off, 92-123 with MTP;
  prefill 1,460-1,840 tok/s; tool call held at 104,649 prompt tokens; needle retrieved at
  117,641. Full 150-run Forge eval through the proxy: **150/150 completion, 150/150
  accuracy, 933.5 s** (`eval/runs/2026-12-10_075412Z`) — every scenario 5/5, 2.18x faster
  than Qwen3.8-27B+DSpine and 4.47x faster than Inkling 2 Mini.
- Rejected the 2-bit 262K rung (UD-IQ2_M): IQ3_XXS already holds 131K with better
  top-1 (89.96 vs 88.00), and 262K needed a KV block this quant cannot afford. 887 tests.

## 2026-11-19 — Qwen3.8-27B-pi-adapted (LoRA) becomes the default; thinking-on; 160K context

- **New profile `Qwen3.8-27B-pi-adapted`** — the pi-adapted LoRA from harness-hub
  (319 MB F16) over the existing `UD-Q3_K_XL` base, i.e. no second 13 GB download. RL-trained
  inside unmodified pi. Card (corrected): SWE-bench Pro hard-51 39.2% -> 64.7%,
  Terminal-Bench 2.1 39.5% -> 55.8%, turns per solved task 23 vs 59. Sibling
  `Qwen3.8-27B-pi-adapted-nothink` pins `--reasoning off`.
- **LoRA plumbing** mirrors the drafter path: `ModelProfile.lora` -> `LORAS` registry ->
  `--lora` in `build_argv` -> `download_lora`. Missing adapter warns loudly and serves the
  base model rather than refusing to boot.
- **Thinking-on by default** (`--auto-no-thinking` flipped to off in `cli.py`,
  `proxy/server.py` and `proxy/handler.py`): the proxy no longer forces
  `enable_thinking=false` on no-tool requests, including for direct `_handle` callers.
  Driven by the new default model, whose reasoning is the point.
- **Context 120000 -> 160000** for the adapted profile after a local TTS server freed ~1 GB
  (~26 KB VRAM per context token; 160K leaves ~1.4 GB free, 192K only 0.7 GB).
- **`context_budget` 12000 -> 120000 for the adapted profile only.** The base model's
  measured 2026-08-31 tool-call cliff (~20-27K prompt tokens) does NOT reproduce on the
  adapter: 24/24 tool calls at 16K-98K backend-direct, 19/20 through the proxy at a 120K
  budget. The base profile keeps 12000 — its cliff is real.
- Verified: `cg server start -m Qwen3.8-27B-pi-adapted` boots adapter scale 1.0 + DSpine
  n_max=4 together at 160K ctx (21.1 GB, ~1.4 GB free); end-to-end `pi --print` fixed a
  failing 4-test repo in 67 s. Decode 60-63 tok/s vs 70.6 without the adapter. 810 tests.

## 2026-10-28 — v0.24.0: LFM3-1.7B (256K long-context tiny tier) + llama.cpp pin bump
- **Pin bump**: `d77256999` → `39febd2ad` (llama.cpp 0.8.0-dev) for `LLM_ARCH_LFM3`
  (#31252 text+VL, #31257 audio+omni, #31283 video input). Rebuilt, `cg server version`
  matches the pin. Smoke-tested through `cg server start`: Flint (MoE + q8_0 KV @128K) and
  LFM3-1.7B (256K ctx) both emit clean tool calls. 747 unit tests pass.
- **New profile `LFM3-1.7B-Q8_0`** — tri-hybrid 1.73B, 256K ctx verified at ~4.5 GB VRAM
  (only 6 of 24 layers hold KV), ~150 tok/s, temp 0.1 / top_k 50 / rp 1.1.
- **Full Forge 30-scenario eval (150 runs, proxy mode, 24 min): 144/150 (96%) completion,
  129/150 (86%) accuracy.** Ties MiniCPM5-2B (85%) at 2/3 the params and 2x the context, but
  ~2x the wall time (1444s vs 766s). Wins where MiniCPM5 is weak (inconsistent_api_recovery
  100/100 vs 40/80; conditional_routing 100/100 vs 60/100; data_gap_* 100%); loses
  error_recovery (60/60 vs 100/80) and grounded_synthesis (60/20 vs 60/80).
- **Root cause of 4 of the 6 misses**: after a tool raises `TypeError`, string args are
  re-emitted double-quoted (`count: "0010"` → `"\"0010\""`). Direct calls render
  correctly — retry-context drift, not reasoning failure. The other 2 are
  `_ToolCallExhausted` on `sequential_reasoning_stateful`. Card caveat ("not recommended for
  agentic coding") holds; added as a long-context tiny tier, NOT a coding worker.
- Artifacts: `eval/runs/2026-10-28_143636Z/`; docs/models.md + CLAUDE.md updated.
- Qwen3.8-27B (systemd default) was NOT re-smoke-tested on this pin — its GGUF is absent on
  the test host.

## 2026-09-11 — Thinking mode allowed safely + reliably on the plain path
- Plain (no-tool) requests previously dropped captured thinking entirely (Forge parses
  reasoning_content only for tool-call responses) and could return EMPTY content when
  reasoning ate max_tokens (the cliff auto-no-thinking existed to avoid).
- Fix: `_ReasoningCaptureHttp` wrapper recovers reasoning_content for text responses
  into `client.last_thinking`; plain path relays it per `reasoning_replay`
  (keep-last → reasoning_content field, full → content, none → drop).
- Thinking levels/control follow current-day llama.cpp conventions: per-request
  `reasoning_effort` (OpenAI-style) + `thinking_budget_tokens` forwarded verbatim;
  new `--thinking-budget-tokens` (default 4096) bounds plain-path thinking; empty-after-
  thinking retries once with enable_thinking=false. auto-no-thinking default unchanged.
- Verified live on Qwen3.8-27B-UD + MiniCPM5-2B (content + reasoning_content in both
  plain and stream). 711 unit tests pass; ruff clean (22 legacy lint errors also fixed).
- Report: `plans/2026-09-11_thinking-mode.md`.

## 2026-08-08 — v0.16.2 released: honest presentation + measured results
- Full release protocol executed: v0.16.2 (13 rules, corrected eval tables, respond() bug
  story, limitations) pushed + tagged + CI-published to PyPI + GitHub Release created.
- v0.16.1 was published with the pre-rewrite README (tag pushed before the rewrite);
  PyPI shows the latest version's description so v0.16.2's honest README is the public face.

## 2026-08-08 — Presentation rewrite (honest, non-commercial README)
- Rewrote README.md from a feature/marketing list into a direct, honest presentation:
  value prop, "what it isn't" scoping, all 13 rules (was silently missing dup_write + lint),
  measured eval tables with run IDs + dates, the respond() bug story with real log lines,
  model guidance, real worker-use section, and an explicit limitations/footguns section.
- pyproject description aligned to the same tone ("A safety + reliability proxy...").
- ⚠️ v0.16.1 was pushed+tagged before the rewrite (user said "wait" after the tag push) —
  the old README is live on PyPI for 0.16.1. Plan: ship the new presentation as v0.16.2
  (PyPI shows the latest version's description), optionally yank 0.16.1. Awaiting user go.

## 2026-08-08 — Re-eval of all models under v0.16.1 (respond() fix) — done
- Re-ran full 150-run Forge eval (proxy mode) for Qwen3.5-9B, Ornith, LFM2.5 on the isolated
  stack (:8090/:8082). The systemd service shares the launcher pid file with cg server start
  and auto-restarted 60s after stop (killed two runs mid-way) — temporarily moved the unit
  file away for the window, restored after.
- **Results (v0.16.1):**
  | Model | Completion | Accuracy |
  |---|---|---|
  | Qwen3.5-9B | **150/150 (100%)** | 138/150 (92%) |
  | Ornith-1.0-9B | **150/150 (100%)** | **143/150 (95%) — top** |
  | Qwen3.6-27B | **149/150 (99.3%)** | 141/150 (94%) |
  | LFM2.5-2.6B | 139/150 (92.7%) | 100/140 (71%) |
- tool_selection restored 0/5 → 5/5 for Qwen3.5-9B/Ornith/Qwen3.6-27B (the bug was the entire
  delta from 93%). **LFM2.5's tool_selection 0/10 is GENUINE** (never calls respond(); 0
  pass-throughs in proxy log) and its 0% data-heavy accuracy stands — card caveat confirmed.
- Shared weakness across all local models: data-heavy recovery scenarios 0-60% accuracy.
- Runs (gitignored): 2026-08-08_142633Z (Qwen3.5), 2026-08-08_144837Z (Ornith),
  2026-08-08_153811Z (LFM2.5); Qwen3.6: 2026-08-07_151927Z.
- Docs updated: docs/models.md (comparison table + per-model corrected numbers),
  README.md, CLAUDE.md, BACKLOG.md investigation closed.

## 2026-08-07 — v0.16.1: fix proxy eating respond() calls (terminal-tool workflows)
- **Bug:** since v0.7.4 (2026-06-01) the proxy converted respond()→text even when the agent
  declared a respond tool. Every terminal-tool workflow (Forge evals, custom respond() agents)
  looked like a prose failure — tool_selection went 5/5 (pre-v0.7.4, May 31 runs 150/150) to
  0/5 for every model since. The "prose quirk" diagnosis for Ornith/LFM2.5/Qwen3.6-27B was wrong.
- **Fix (handler.py):** declared respond tool → pass the call through to the agent (10/10
  pass-throughs, 0 conversions in re-test); plus terminal-tool enforcement injection ("call the
  respond tool with your final answer") and a terminal-aware retry nudge for respond-declared
  requests; real-agent (bash/read/edit/write) requests unchanged (prose termination stays).
- **Tests:** new tests/unit/test_handler_respond.py (9 tests). 556/556 pass. `_text_retry_nudge`
  kept for real agents; `_terminal_retry_nudge` added.
- **Verified:** tool_selection + stateful 0/5 → **5/5 each; 20/20 (100%)** on a 4-scenario
  control run (basic_2step, argument_fidelity unaffected). **Full 150-run eval re-run under
  the fix: 149/150 (99.3%) completion, 141/150 (94%) accuracy** — vs 138/150 (92%) pre-fix;
  the only loss left is one relevance_detection timeout. Runs:
  eval/runs/2026-08-07_151927Z/ (fixed) vs 2026-08-07_123232Z/ (buggy).

## 2026-08-07 — Qwen3.6-27B added (max-ctx profile, 48K q8_0 KV)
- Downloaded Qwen3.6-27B-UD-Q4_K_XL (17.9 GB, unsloth/Qwen3.6-27B-MTP-GGUF) into cg cache
- Empirical max-ctx sweep on RTX 3090 Ti (24 GB shared desktop): weights+compute peak ~20.25 GB;
  q8_0 KV @48K = +1.54 GB → 22.35 GB total, **7/7 boots OK**. 56K+/64K fail (single KV block
  >1.79 GB can't allocate — driver VA fragmentation after many large load/unload cycles);
  32K f16 KV (2.05 GB block) and MTP spec decoding hit the same wall
- Key findings: `-ub 256` keeps the flash-attn compute buffer ~150 MiB (default ubatch 2048
  intermittently fails to find a contiguous block); q8_0 KV required (f16 doesn't fit 40K+);
  no MTP at 48K; small `cudaMalloc failed` errors = fragmented allocator state, reboot fixes
- Verified: generation + clean read/respond tool calls through the proxy (smoke test green)
- Added profile `Qwen3.6-27B-UD-Q4_K_XL` (48K ctx, q8_0 KV, -ub 256) + docs/models.md + CLAUDE.md
- Forge eval subset (4 scenarios × 3 runs, proxy mode): **8/12 completion, 9/9 (100%) accuracy**
  on completed runs. tool_selection 0/3: correct tool sequence (lookup_user→get_permissions) but
  answers in prose instead of calling the terminal respond() tool (Ornith-class quirk)
- **Full Forge 30-scenario eval (150 runs, proxy mode, 2h): 138/150 (92%) completion,
  131/140 (94%) accuracy** — completion -1pp vs Qwen3.5-9B (93%), accuracy parity (94%),
  vs LFM2.5 71% acc. All 10 tool_selection+stateful losses = prose quirk; 2 timeouts;
  data_gap_recovery_extended 20% acc (reports missing recovered fields, same class as LFM2.5 0/10).
  Runs: eval/runs/2026-08-07_123232Z/
- **Worker test (2026-08-07, cg-worker via isolated stack :8090/:8082):** 2/2 real tasks passed
  first try — README model table (committed d5afbab) + FORGE_EVAL_BACKEND_URL env override
  (local, eval/ gitignored). Terminated cleanly in real delegation (prose quirk did NOT manifest).
  Verdict: viable worker; Qwen3.5-9B stays default. Full report:
  plans/2026-08-07_qwen3.6-27b-worker-assessment.md

## 2026-06-27 — Ornith-1.0-9B assessment
- Booted Ornith-1.0-9B Q8_0 (200K ctx) on cg's llama.cpp :8080 + guardrails proxy :8081; smoke-tested tool calls through both layers (green)
- Prong 1 (real task): delegated the open `stagnation_threshold` config-plumbing bug to Ornith via cg-worker — PASSED first try (1-line edit + 1 test, 488 green, no rework). Independently verified
- Prong 2 (benchmark): patched `run_forge_eval.py` to take `--model`, ran Forge 30-scenario eval (150 runs, proxy mode). Result: **140/150 (93%), 94% correctness = parity with Qwen3.5-9B**. cg fully transparent (0 blocks/nudges)
- **Root-cause traced:** Ornith's only failures (tool_selection ×2, 0/5 each) are NOT tool-picking or arg-formatting — it picks tools and extracts args perfectly. It **answers in prose instead of calling the terminal `respond()` tool** (respond() fired only 2×/150 runs). Fatal for strict-terminal workflows, harmless otherwise
- Doc updates: README.md, docs/models.md, CLAUDE.md (Ornith now evidence-based); new reports/2026-06-27_ornith-assessment.md; this HISTORY entry
- Uncommitted working changes: run_forge_eval.py `--model` flag, middleware.py stagnation_threshold fix + test. Verdict: keep Qwen3.5-9B default; Ornith is a viable alternate, not an upgrade

## 2026-06-15 (session 2) — Autopilot
- Reviewed last session findings: reliability campaign (Qwen 5/5), security fixes (3 exfil bypasses), Gemma 4 12B Coder rejected
- Infrastructure: Qwen3.5-9B on :8080, guardrails proxy on :8081, both healthy
- Uncommitted changes from last session: network rule fixes, defaults() fix, dead code cleanup, tests, docs
- Created BACKLOG.md with 2 active investigations + 1 active task (uncommitted work)
- Next: commit uncommitted work, then start exfil vector investigation
