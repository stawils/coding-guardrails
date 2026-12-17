"""Model profiles — sampling defaults and hardware requirements.

Each profile maps a model identifier to its characteristics for the proxy.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelProfile:
    """A model's hardware and sampling characteristics."""

    name: str
    family: str  # e.g. "Qwen3.6"
    quant: str  # e.g. "Q3_K_M"
    file_size_gb: float
    vram_required_gb: float
    context_tokens: int
    architecture: str  # "dense" or "moe"
    active_params_b: float  # active parameters in billions
    swe_bench_verified: float | None  # SWE-bench Verified score (0-100)
    sampling: dict  # default sampling parameters
    boot_flags: list[str]  # extra llama-server flags
    context_budget: int | None = None  # Layer-1 compaction budget (tokens);
    # None = use the --context-budget global default. Measured 2026-08-31:
    # tool-calling through the proxy is solid below ~11K prompts, flaky at
    # 13-19K regardless of temperature — cap well under the cliff.
    drafter: str | None = None  # key into server/sources.py DRAFTERS: a
    # speculative-decoding draft model the launcher attaches with -md. Its
    # VRAM is added on top of vram_required_gb by the backend manager's gate.
    spec_n_max: int | None = None  # override DRAFTERS[...].n_max (tokens
    # drafted per verify step); lower it to buy context on a tight GPU.
    lora: str | None = None  # key into server/sources.py LORAS: a LoRA
    # adapter the launcher attaches with --lora. Composes with `drafter`
    # (verified together 2026-11-19); its VRAM is folded into
    # vram_required_gb by the profile author, not added by the gate.
    reasoning_efforts: tuple[str, ...] | None = None  # levels the model's chat
    # template accepts, top-level. The proxy maps anything else to the nearest
    # supported level instead of forwarding a value the template rejects (Qwen4
    # 400s on "medium"; its template also 500s if the value is nested inside
    # chat_template_kwargs). None = forward whatever the client sent.
    llama_build: str = "main"  # key into server/version.py BUILDS: which
    # compiled llama.cpp tree can load this model. "main" = upstream master;
    # "dspine" = the fork whose only extra is --spec-type draft-dflash, which
    # the Qwen3.8-27B profiles' drafter needs. A missing flavor binary is a
    # hard error naming `cg server build --flavor <name>`, never a silent start.


# fmt: off
PROFILES: dict[str, ModelProfile] = {
    # ── Gemma 4 26B A4B QAT (MoE, 25.23B total / 3.8B active) ──
    # Quantization-Aware Training: 14.25 GB at Q4 with ~85.6% top-1 vs BF16
    # (vs 70.2% for naive Q4_0 — QAT lattice needs Unsloth UD-Q4_K_XL).
    # Native 256K context; runs 200K on 24 GB GPU with q8_0 KV cache.
    # Measured: 19.75 GB VRAM at 200K ctx (q8_0 KV), 2.8 GB headroom.
    # No MTP for Gemma 4 (llama.cpp #22747). Sliding-window attn keeps
    # KV cache tiny: only 5 global layers of 30 hold full sequence.
    "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL": ModelProfile(
        name="gemma-4-26B-A4B-it-qat-UD-Q4_K_XL",
        family="Gemma4",
        quant="UD-Q4_K_XL (QAT)",
        file_size_gb=14.25,
        vram_required_gb=15.0,  # 16K ctx: 14.25 weights + ~0.5GB KV (MoE sliding-window) — fits 24GB shared GPU
        context_tokens=16384,
        architecture="moe",
        active_params_b=3.8,
        swe_bench_verified=None,
        sampling={"temperature": 1.0, "top_k": 64, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1"],
    ),
    # ── Ornith-1.0-9B (Dense, qwen3_5 arch, 256K ctx, reasoning) ──
    # DeepReinforce RL post-train on Qwen3.5-9B (same hybrid linear/full
    # attention, same vocab). Reasoning model: <think>...</think> +
    # reasoning_content, which SafeLlamafileClient already captures.
    # Official GGUF only — NO Unsloth UD, NO MTP tensors, so do NOT pass
    # --spec-type draft-mtp. Sampling from the model card (agentic).
    # Benchmarks are disputed — this profile exists for local testing.
    "Ornith-1.0-9B-Q8_0": ModelProfile(
        name="Ornith-1.0-9B-Q8_0",
        family="Qwen3.5",
        quant="Q8_0",
        file_size_gb=9.5,
        vram_required_gb=18.0,
        context_tokens=262144,
        architecture="dense",
        active_params_b=9.0,
        swe_bench_verified=69.4,
        sampling={"temperature": 0.6, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto", "-np", "1"],
    ),
    # ── Qwen3.8-27B (Dense, 27B, 256K ctx, MTP, qwen3_5 arch) ──
    # Released Aug 2026. Same qwen3_5 hybrid arch as Qwen3.5-9B (MTP supported).
    # 64 layers: 48 Gated DeltaNet (recurrent, ~no KV) + 16 full-attention (KV
    # grows only there) — cheap KV for long ctx. Native 262144 ctx, 1M via YaRN.
    # Multimodal (vision+video) in the source model; text-only GGUF for agent use.
    # 27B BF16 = ~54 GB — impossible on 24 GB. UD-Q3_K_XL (13.44 GB) is the max
    # ctx play: 131072 (128K) with q4_0 KV + MTP draft fits the 24 GB card with
    # ~2 GB headroom (measured: 20.5 GB used / 2.1 free). q8_0 KV + MTP OOMs at
    # 128K (model loaded but decode graph exceeded free VRAM); q4_0 KV halves KV
    # (16 KiB/token) and frees room for the MTP draft. UD-Q4_K_XL (17.9 GB)
    # would cap ctx at ~16-24K — wasted for a 256K-native long-horizon model.
    # Sampling = official generation_config (temp 1.0, top_k 20, top_p 0.95).
    # Vendor: SWE-bench Pro 61.7, Terminal-Bench 73.0, LiveCodeBench 90.3,
    # GPQA 89.2 — sizable agentic gains over Qwen3.6-27B. Apache-2.0.
    "Qwen3.8-27B-UD-Q3_K_XL": ModelProfile(
        name="Qwen3.8-27B-UD-Q3_K_XL",
        family="Qwen3.8",
        quant="UD-Q3_K_XL",
        file_size_gb=13.44,
        vram_required_gb=16.4,  # target-only footprint (the drafter adds 1.4 via DRAFTERS, so the gate needs 17.8). MEASURED 2026-11-09 with the DSpine drafter attached @120K ctx, q4_0 KV: 20,934 MiB used on a 3,425 MiB desktop baseline -> 17.5 GB incremental, i.e. 16.1 target + 1.4 drafter. 16.4 = measured + 0.3 cushion. Below the gate llama-server OOMs or falls back to host copies; the manager queues/503s instead of thrashing.
        context_tokens=120000,
        context_budget=12000,  # tool-call cliff ~20-27K (prose fallback); solid <~11K, flaky 13-19K (measured 2026-08-31). TieredCompact at 75% -> ~9-11K prompts.
        architecture="dense",
        active_params_b=27.0,
        swe_bench_verified=61.7,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1"],
        # Speculative decoding: DSpine draft model (-md) instead of the MTP head.
        # MEASURED 2026-11-09 (RTX 3090 Ti, this quant, 120K ctx, q4_0 KV,
        # mmproj attached): see plans/2026-11-09_dspine-qwen3.8-27b-llama-cpp.md.
        # Short-ctx decode 46.3 -> ~94 tok/s (84 at this 120K config); 150-run
        # Forge eval 3846.6s -> 2030.7s (1.89x), correctness 146/150 -> 149/150.
        # DSpine drafts a
        # 16-token block but only n_max=4 is worth verifying here; n_max 15
        # costs 1.7 GB of context for no extra speed on a Q3 target.
        drafter="Qwen3.8-27B-DSpine-b16-Q4_K_M",
        spec_n_max=4,
        llama_build="dspine",  # --spec-type draft-dflash is fork-only
    ),
    # ── Qwen3.8-27B-pi-adapted (LoRA over the UD-Q3_K_XL base above) ──
    # harness-hub's RL adapter trained inside unmodified pi (AsyncGRPO + LoRA
    # r=32 on all-linear), released 2026-11-06. Same base GGUF as the profile
    # above — no second download; the adapter is a 319 MB F16 GGUF in LORAS.
    # Card (corrected; pi harness, one attempt/task, 100 steps, thinking OFF):
    #   SWE-bench Pro hard-51 39.2% -> 64.7%, Terminal-Bench 2.1 39.5% -> 55.8%,
    #   turns per solved task 23 vs 59. Vendor scores are NOT comparable to the
    #   Qwen3.8-27B card (different harnesses/budgets), so swe_bench_verified
    #   stays None rather than borrowing a number from a different benchmark.
    # Thinking: NOT pinned off. llama.cpp defaults to --reasoning auto, which
    # reads the Qwen3.8 template and thinks — same as the base profile above, so
    # switching profiles does not silently change the reasoning contract. The
    # adapter was TRAINED thinking-off and its headline numbers are thinking-off,
    # but the card also measured thinking-on: SWE-bench Pro 74.5% vs 64.7%, and
    # Terminal-Bench 2.1 56.6% on both. So "off" buys ~4.5x fewer generated
    # tokens and ~1/3 the model calls, it does NOT buy accuracy (card: +10 pts
    # thinking-on, p=0.23 on 51 tasks). Use the -nothink sibling below when the
    # token/latency budget is the binding constraint.
    # Card sampling on a thinking-off run is the TRAINING sampling (temp 0.8,
    # top_p 1.0), not the base model's 1.0/0.95/20 — kept here.
    # MEASURED 2026-11-19 (RTX 3090 Ti, this quant): boots with the DSpine
    #   drafter attached. Decode 60-63 tok/s vs 70.6 for the DSpine-only base
    #   (~12% cost of LoRA in the verify graph); acceptance stayed 0.58-0.80.
    #   End-to-end pi run fixed a failing 4-test repo in 67 s.
    # CONTEXT: 160000, raised from 120000 after a local TTS server stopped and
    #   freed ~1 GB. Measured KV cost on this profile (q4_0 K and V):
    #   160K -> 21,068 MiB used / 1,517 free; 192K -> 21,880 / 704 free.
    #   => ~26 KB per context token, so 192K boots but leaves under 0.7 GB on a
    #   shared desktop (ComfyUI/browser spikes OOM it). 160K is the headroom
    #   point. NOTE: this is the BACKEND window — the agent-visible context is
    #   still capped by the proxy --context-budget (12000 here), which exists
    #   because tool-calling degrades past ~20-27K prompt tokens.
    "Qwen3.8-27B-pi-adapted": ModelProfile(
        name="Qwen3.8-27B-pi-adapted",
        family="Qwen3.8",
        quant="UD-Q3_K_XL + pi LoRA (F16)",
        file_size_gb=13.44 + 0.32,
        vram_required_gb=16.9,  # target + ~0.3 adapter buffers, MEASURED
        # 2026-11-19 @160K ctx with the drafter attached: 21,068 MiB used on a
        # 2,375 MiB desktop baseline -> 18.25 GB incremental, minus the
        # drafter's 1.4 (DRAFTERS) = 16.85 target+lora. Gate = 16.9+1.4=18.3.
        context_tokens=160000,
        context_budget=120000,  # PROBED 2026-11-19: the base model's
        # 20-27K tool-call cliff does NOT reproduce on this adapter. Backend
        # direct: 4/4 tool calls at 16K/24K/32K/49K/65K/98K prompt tokens
        # (24/24). Through a proxy at --context-budget 120000: 19/20 over the
        # same grid, the single miss uncorrelated with length (98K clean).
        # TieredCompact fires at 75% -> ~90K prompts, inside the probed range.
        # Backend window is 160000, leaving ~40K for completion.
        architecture="dense",
        active_params_b=27.0,
        swe_bench_verified=None,
        sampling={"temperature": 0.8, "top_p": 1.0},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1"],
        lora="Qwen3.8-27B-pi-adapted",
        drafter="Qwen3.8-27B-DSpine-b16-Q4_K_M",
        spec_n_max=4,
        llama_build="dspine",  # --spec-type draft-dflash is fork-only
    ),
    # Same adapter, thinking pinned OFF: the mode the adapter was trained and
    # benchmarked in (card: 4.5x fewer generated tokens, ~1/3 the model calls,
    # level with the base model's xhigh thinking on Terminal-Bench 2.1, 10
    # points behind on SWE-bench Pro hard-51). Pick this when a run is
    # token/latency bound. Caveat: the proxy's 12000-token compaction budget is
    # untouched by this profile — thinking-on runs can burn it before the agent
    # finishes, which is one more reason to have the explicit off mode here.
    "Qwen3.8-27B-pi-adapted-nothink": ModelProfile(
        name="Qwen3.8-27B-pi-adapted-nothink",
        family="Qwen3.8",
        quant="UD-Q3_K_XL + pi LoRA (F16)",
        file_size_gb=13.44 + 0.32,
        vram_required_gb=16.9,
        context_tokens=160000,
        context_budget=120000,  # same probe as the main profile above
        architecture="dense",
        active_params_b=27.0,
        swe_bench_verified=None,
        sampling={"temperature": 0.8, "top_p": 1.0},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q4_0", "-ctv", "q4_0", "-np", "1",
                     "--reasoning", "off"],
        lora="Qwen3.8-27B-pi-adapted",
        drafter="Qwen3.8-27B-DSpine-b16-Q4_K_M",
        spec_n_max=4,
        llama_build="dspine",  # --spec-type draft-dflash is fork-only
    ),
    # ── Flint (MoE, 39.8B total / 2.5B active, 256K ctx, Apache-2.0) ──
    # Recursive's agentic-coding MoE (released 2026-10-21), trained from
    # scratch with their "Eureka Machine" automated-research loop. 49 layers:
    # 2 dense + 47 MoE (256 routed experts, 6/token + shared expert). 35
    # sliding-window layers (window 513) + 14 full-attention layers — KV only
    # grows on the 14 full layers, so long ctx is cheap. Per-head QK RMSNorm +
    # attention sinks; no positional encoding on full-attention layers.
    # Only 2.5B active params/token → fast decode. Vendor: Terminal-Bench 2.1
    # 54.9, SWE-bench Pro v2 89.7, SWE-bench Verified 74.2, LiveCodeBench v6
    # 80.3, IFBench 89.2, IFEval 95.1. Requires llama.cpp >= d77256999
    # (LLM_ARCH_FLINT, #30928) — pin bumped 2026-11-01.
    # MEASURED 2026-11-01 (RTX 3090 Ti 24 GB shared desktop, UD-Q3_K_XL):
    #   128K ctx q8_0 KV boots clean; incremental VRAM ~20.0 GB (2.5 GB desktop
    #   baseline → 22.3 GB used, ~0.7 GB free); ~107 tok/s decode (2.5B active).
    #   Full 150-run proxy eval: 145/150 completion (96.7%), 135/150 accuracy
    #   (90%), 24 min wall (fastest 40B-class run; Qwen3.8-27B took 38 min).
    #   All compaction_chain + data_gap_* 100%. Weak: tool_selection 40%
    #   (answers in prose instead of calling respond() → Forge retry exhaustion),
    #   argument_transformation (number aggregation), one repetition loop →
    #   backend 500 on a malformed 16K-token summarize call.
    # Card sampling: temp 1.0, top_p 0.95, top_k 20. No MTP tensors.
    "flint-UD-Q3_K_XL": ModelProfile(
        name="flint-UD-Q3_K_XL",
        family="Flint",
        quant="UD-Q3_K_XL",
        file_size_gb=18.49,
        vram_required_gb=19.9,  # measured incremental ~20.0 GB @128K q8_0 KV (2.5B active, 14 KV-holding layers); gate just below the measured floor so a ~2.5 GB desktop baseline still loads
        context_tokens=131072,
        architecture="moe",
        active_params_b=2.5,
        swe_bench_verified=74.2,
        sampling={"temperature": 1.0, "top_p": 0.95, "top_k": 20},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1"],
    ),
    # ── LFM2.5-2.6B (Dense hybrid, 2.6B params, 128K ctx, BF16) ──
    # Liquid AI LFM2.5 — agentic post-trained (RL inside agentic harnesses).
    # Hybrid arch: 22 double-gated short-conv blocks + 8 GQA attention layers.
    # Official BF16 GGUF — maximum precision, zero quantization (~5.4 GB).
    # Context: GGUF train ctx is 128000 (llama-server warns/caps above that) —
    # 128000 is the max usable ctx; 8 GQA layers hold KV, so the 128K KV cache
    # is tiny (~2 GB at f16) — fits 24 GB easily.
    # Card: "pure reasoning model" (always thinks), tool-use via llama.cpp jinja.
    # Card explicitly says NOT recommended for agentic coding / knowledge-heavy
    # tasks — validated as a worker before trusting (see docs/models.md).
    # No MTP. Sampling from the model card: temp 0.1, top_k 50, rep_penalty 1.1.
    "LFM2.5-2.6B-BF16": ModelProfile(
        name="LFM2.5-2.6B-BF16",
        family="LFM2.5",
        quant="BF16",
        file_size_gb=5.4,
        vram_required_gb=9.0,  # 5.0 weights + ~2 GB KV @128K f16 + buffers
        context_tokens=128000,
        architecture="dense",
        active_params_b=2.6,
        swe_bench_verified=None,
        sampling={"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
        boot_flags=["--jinja", "--flash-attn", "auto", "-np", "1",
                     "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1"],
    ),
    # ── Qwen3.5-9B (Dense, 9B params, 200K ctx, MTP) ──
    # Fastest option with proven tool-use reliability. Boot: llama-server with
    # --spec-type draft-mtp for ~1.5-2x speedup.
    # MEASURED 2026-07-17: actual footprint at 200K ctx (with MTP) ≈ 13-15.3 GB
    # (hybrid 3:1 linear:full attention → only ~1/4 of layers hold growing KV, so
    # the 200K KV cache stays small). The old 18.1 GB gate was ~3 GB over-
    # conservative and deadlocked on the shared 24 GB card whenever the agent's
    # embedding model (embeddinggemma, ~0.9 GB) was also loaded — every turn needs
    # both. Gate lowered to 16.5 GB (measured + ~1.2 GB margin): coexists with the
    # embedding model, no context cut, no KV-quant change. Re-raise if real peak
    # usage during long agentic turns is observed above ~16 GB.
    # ── Qwen3.6-27B (Dense hybrid, 27B params, 262K native ctx, MTP file) ──
    # qwen3next arch (Gated DeltaNet SSM + Gated Attention hybrid): 64 layers in
    # 16×(3×DeltaNet→FFN → 1×Attention→FFN) blocks — only 16 layers hold growing
    # KV, so KV is 65,536 B/token f16 / 32,768 B/token q8_0.
    # Native ctx 262,144 (extensible to 1M); Unsloth UD-Q4_K_XL = 17.9 GB file.
    # MEASURED 2026-08-07 (RTX 3090 Ti, 24 GB, shared desktop):
    #   - Weights + compute peak at ~20.25 GB; q8_0 KV @ 48K = +1.54 GB → 22.35 GB
    #     total, 7/7 boots OK. 56K+ q8_0 KV needs a >1.79 GB single block → fails
    #     in the fragmented allocator state (driver VA fragmentation after many
    #     large load/unload cycles on this host). 32K f16 KV needs a 2.05 GB block
    #     (same failure); MTP spec decoding needs the same → MTP off at 48K.
    #   - `-ub 256` keeps the flash-attn compute buffer small (~150 MiB vs ~1.6 GB
    #     without flash-attn); default ubatch (2048) intermittently fails to find a
    #     contiguous block. q8_0 KV required — f16 KV doesn't fit 40K+.
    #   - Tool-calling verified through llama-server: clean read/respond calls.
    # Sampling from Forge registry (model card): temp=1.0, top_k=20, top_p=0.95.
    "Qwen3.6-27B-UD-Q4_K_XL": ModelProfile(
        name="Qwen3.6-27B-UD-Q4_K_XL",
        family="Qwen3.6",
        quant="UD-Q4_K_XL",
        file_size_gb=17.9,
        vram_required_gb=19.5,  # weights 17.9 + compute ~1 + q8_0 KV 1.54 @48K; fits 19-19.7 GB free on shared desktop
        context_tokens=49152,   # max reliable: 48K q8_0 KV (7/7 boots); 56K+ fails (allocator block limit)
        architecture="dense",
        active_params_b=27.0,
        swe_bench_verified=None,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto", "-np", "1",
                     "-ub", "256", "-ctk", "q8_0", "-ctv", "q8_0"],
    ),
    # ── MiniCPM5-2B (Dense, 2.52B, 131K ctx, standard Llama arch, Q4_K_M) ──
    # OpenBMB MiniCPM5-2B (released 2026-09-05), Apache-2.0. 2,516,756,480
    # params, 42 layers, GQA 16 Q / 2 KV heads (KV cache is tiny → 131072 ctx
    # fits a 24 GB card with huge headroom). Standard LlamaForCausalLM arch —
    # llama.cpp loads it directly (no custom kernels), boots on the 2026-07
    # build. Native tool calling + agent training; emits XML-style tool calls
    # that llama.cpp forms into clean OpenAI tool_calls.
    # MEASURED 2026-09-08 (direct + through coding-guardrails proxy, Q4_K_M):
    #   boot clean, ~182 tok/s (RTX 3090 Ti), reasoning_content captured.
    #   Direct eval subset: 30/30 completion (100%), 25/30 (83%) accuracy;
    #   proxy-mode subset: 15/15 (100%) — incl. tool_selection 5/5 (fixes the
    #   LFM2.5-2.6B 0/5: this model calls respond()). data-heavy
    #   data_gap_recovery_extended 60% vs LFM2.5 0%. Full 150-run eval pending.
    # Reasoning model — thinks at length before answering (needs a non-trivial
    # max_tokens budget; content can truncate to '' if the budget is tiny).
    # Card sampling: temperature=1.0, top_p=0.95. No MTP/DSpark in this file.
    "MiniCPM5-2B-Q4_K_M": ModelProfile(
        name="MiniCPM5-2B-Q4_K_M",
        family="MiniCPM5",
        quant="Q4_K_M",
        file_size_gb=1.56,
        vram_required_gb=3.0,  # 1.56 weights + tiny GQA KV (2 KV heads) + buffers
        context_tokens=131072,
        architecture="dense",
        active_params_b=2.52,
        swe_bench_verified=None,
        sampling={"temperature": 1.0, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto", "-np", "1"],
    ),
    # ── LFM3-1.7B (Dense tri-hybrid, 1.73B, 256K ctx, Q8_0) ──
    # Liquid AI LFM3 (released 2026-10-21+, Apache-style LFM Open License 1.0).
    # Tri-hybrid arch: 24 layers = 13 gated short convolutions + 5 sliding-window
    # + 6 global attention → only 6 layers hold growing KV, so 256K context is
    # cheap. Also the base of the LFM3-VL/Audio/Omni family.
    # Requires llama.cpp >= b11960 (cg pin 39febd2ad, arch `lfm3`): older builds
    # reject the GGUF outright.
    # MEASURED 2026-10-28 (RTX 3090 Ti 24 GB, shared desktop, proxy mode,
    # 150 runs): 144/150 completion (96%), 129/150 accuracy (86%), 24 min wall.
    #   - Ties MiniCPM5-2B on accuracy (128/150, 85%) at 2/3 the params and 2x ctx,
    #     but loses on completion and wall time (~2x slower end-to-end). Big wins
    #     where MiniCPM5 is weak: inconsistent_api_recovery 100/100 vs 40/80,
    #     conditional_routing 100/100 vs 60/100. Losses: error_recovery 60/60 vs
    #     100/80, grounded_synthesis 60/20 vs 60/80.
    #   - 4 of the 6 completion misses are ONE quirk, not reasoning: after a tool
    #     raises TypeError, string args come back double-quoted ("\"0010\"").
    #     Direct calls render correctly — retry-context drift. 2 are
    #     _ToolCallExhausted.
    #   - 256K ctx verified: -c 262144 -ctk q8_0 -ctv q8_0 boots clean, ~4.5 GB
    #     server VRAM (6.7 GB with a 2.2 GB desktop baseline). ~150 tok/s decode.
    # Card caveat (validated): "not recommended for agentic coding or complex
    # multi-step reasoning" — treat as a long-context tiny tier, not a coder.
    # Card sampling (agentic): temp 0.1, top_k 50, repeat_penalty 1.1.
    # The QAD-Q4_0 file is the quantization-aware-distilled 4-bit build (≈1 GB);
    # it is NOT profiled — untested on the harness.
    "LFM3-1.7B-Q8_0": ModelProfile(
        name="LFM3-1.7B-Q8_0",
        family="LFM3",
        quant="Q8_0",
        file_size_gb=1.72,
        vram_required_gb=5.0,  # measured ~4.5 GB at full 256K ctx (q8_0 KV, 6 KV-holding layers)
        context_tokens=262144,
        architecture="dense",
        active_params_b=1.73,
        swe_bench_verified=None,
        sampling={"temperature": 0.1, "top_k": 50, "repeat_penalty": 1.1},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
                     "--temp", "0.1", "--top-k", "50", "--repeat-penalty", "1.1"],
    ),
    "Qwen3.5-9B-UD-Q4_K_XL": ModelProfile(
        name="Qwen3.5-9B-UD-Q4_K_XL",
        family="Qwen3.5",
        quant="UD-Q4_K_XL (MTP)",
        file_size_gb=5.7,
        vram_required_gb=16.5,
        context_tokens=200000,
        architecture="dense",
        active_params_b=9.0,
        swe_bench_verified=None,
        sampling={"temperature": 0.7, "top_k": 20, "top_p": 0.9},
        boot_flags=["--jinja", "--flash-attn", "auto",
                     "--spec-type", "draft-mtp", "-np", "1"],
    ),
    # ── Qwen3-8B (Dense, 8.19B params) — the ONE model with a published internal map ──
    # Chosen not for capability (the 27B outclasses it) but because neuron-lens published
    # per-unit labels and fitted Jacobian lenses for this exact checkpoint: 884,736 neuron
    # poles + 1,152 heads, CC-BY-4.0. Serving it through cg makes the agent's own brain the
    # instrumented subject (`neuron-lens/tool/tracer.py`, bf16, needs the HF weights).
    # Q8_0, not Q4: the lenses were fitted on bf16 weights, and a Q4 GGUF is a different
    # network — the internal map would be approximately wrong rather than approximately right.
    # Native 32K context (YaRN to 131K if ever needed). Tool calling via --jinja; Qwen3's
    # recommended thinking-mode sampling is temp 0.6 / top_p 0.95 / top_k 20.
    "Qwen3-8B-Q8_0": ModelProfile(
        name="Qwen3-8B-Q8_0",
        family="Qwen3",
        quant="Q8_0",
        file_size_gb=8.3,
        vram_required_gb=11.5,  # 8.3 GB weights + KV at 32K (q8_0) + flash-attn headroom
        context_tokens=32768,
        architecture="dense",
        active_params_b=8.19,
        swe_bench_verified=None,
        sampling={"temperature": 0.6, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto", "-np", "1"],
        context_budget=11000,  # cg's measured tool-calling cliff is ~11K prompts
    ),
    # ── Inkling 2 Mini (Thinking Machines Lab, 2026-11-20) ──
    # 26.4B total / 3.4B active, 5.4B effective with the loop. A 24-layer MoE
    # whose middle 12 layers run THREE times with shared weights (48 layer
    # applications, arch `inkling2_loop`), 8-of-128 experts, hybrid
    # sliding-window/full attention, native multimodal, 1M ctx, Apache-2.0.
    #
    # - `-ub 128` is load-bearing, not taste: the default ubatch builds a
    #   compute buffer that reached ~13.5 GB at 128K ctx and made the model
    #   silently fall back to CPU on other setups (default `-b 2048` also
    #   tripped OOM reports). Measured VRAM for this profile is in the entry
    #   below once Step 4 of plans/2026-11-22_inkling-2-mini.md is done.
    # - NO drafter: Inkling's DSpark draft needs upstream #32218 (open), and
    #   this pin rejects that GGUF (`markov_w1` shape / unknown head tensors).
    #   Do not add `--spec-type draft-dspark` here until #32218 merges.
    # - Sampling from the Unsloth run guide: temp 1.0, top_p 1.0, top_k 0,
    #   min_p 0.0. `reasoning_effort` in chat_template_kwargs WORKS (measured
    #   2026-11-22: "none" gave 80 tokens + correct content on a factual ask),
    #   so the proxy's effort forwarding reaches this template. But a coding
    #   prompt at max_tokens=700 still spent all 700 on reasoning and returned
    #   EMPTY content — budget output tokens generously for agentic turns.
    #   The template also preserves reasoning across turns by default
    #   (`--no-reasoning-preserve` disables it) — that costs prompt tokens in
    #   multi-turn, which is what context_budget has to survive.
    # - Measured decode 2026-11-22: 53 t/s @32K, 30 t/s @163K, ~1.3 s for a
    #   clean tool call. Tool calls come out as proper OpenAI tool_calls.
    # - Cost is PREFILL, not decode: 426 t/s prefill on a 19K prompt (~45 s to
    #   first token at 19K from cold, ~150 s at 98K) vs 39-42 t/s decode. A
    #   long agent transcript is expensive per turn; llama-server's prompt
    #   cache only helps the shared prefix.
    # - PPL 2026-11-22: 6.7260 (-fa off) / 6.7618 (-fa on) on cg's own docs,
    #   i.e. upstream CUDA-NaN bug #32710 does NOT reproduce on this 3090 Ti
    #   (SM 86) without its `-ncmoe 8` flag.
    "Inkling-2-Mini-IQ4_NL": ModelProfile(
        name="Inkling-2-Mini-IQ4_NL",
        family="Inkling2",
        quant="IQ4_NL",
        file_size_gb=17.63,
        # MEASURED 2026-11-22 (RTX 3090 Ti, 2.1 GB desktop baseline, q4_0 KV,
        # -ub 128): 20,070 MiB used @32K / 20,905 @98K / 21,030 @163K →
        # 17.9-18.9 GB incremental. 16.33 GB of weights land on CUDA0 and
        # 0.47 GB stays host-mapped (49/49 layers offloaded either way).
        # The compute buffer is the ctx-driven term: 838 MiB @32K → 2,422 @98K
        # (default ubatch instead reached ~13.5 GB at 128K on other setups and
        # silently pushed the model onto the CPU — hence -ub 128 in boot_flags).
        vram_required_gb=19.0,
        context_tokens=98304,  # MEASURED: boots + generates with ~2.1 GB free
        context_budget=73728,  # MEASURED 2026-11-22: probe_longctx.py against
        # :8092 direct held tool-calling 10/10 from 2K to 98K — no prose
        # fallback, no empty content, finish_reason=tool_calls at every size.
        # This is the OPPOSITE of the base Qwen3.8-27B cliff; do not inherit it.
        # The probe proves tool-call SHAPE only — long-ctx ANSWER QUALITY is
        # still unmeasured, which is why this sits at 75% of the window rather
        # than at the ceiling.
        architecture="moe",
        active_params_b=5.4,  # includes the 3 passes; 3.4B unique weights/token
        swe_bench_verified=79.2,  # vendor: SWE-bench Verified (bash only)
        sampling={"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0},
        boot_flags=["--jinja", "--flash-attn", "auto",
                    "-ctk", "q4_0", "-ctv", "q4_0",
                    "-ub", "128", "-np", "1"],
    ),
    # ── Qwen4-35B-A3B (MoE, 35B total / 3B active, 1M native ctx) ──
    # Apache-2.0, released 2026-12-04. Arch `qwen4exp`: 40 layers in 10 blocks of
    # 3 Gated DeltaNet + 1 Qwen Sparse Attention, 256 experts (top-8 + shared).
    # Two extra tables ship inside the GGUF: a 20B n-gram "engram" (layer 2,
    # `per_layer_token_embd`) and a 2B MTP head — which is why MTP needs no
    # drafter file here, unlike the Qwen3.8 DSpine profiles.
    # MEASURED 2026-12-09 (RTX 3090 Ti, this quant, 131072 ctx, q8_0 KV,
    # --lazy-mode on): boots in 30 s; device = 16.9 GB model + 1.86 GБ context
    # + 0.37 GB compute; nvidia-smi 21,812 MiB used on a 3,614 MiB desktop base
    # => 17.77 GiB incremental (gate 18.2). Decode 86 tok/s with MTP off and
    # 92-123 with it (depth 1 vs 2 is inside the noise at n=2; depth 3 slightly
    # worse — keep the vendor default 2). Prefill 1,460-1,840 tok/s up to a
    # 117,641-token prompt. Tool calling held at 104,649 prompt tokens and a
    # needle was retrieved at 117,641 — no context cliff, unlike base 27B.
    # Consequence of that: 14.2 MB of context per 1K tokens (DeltaNet state is
    # in it), so 262K needs a 2-bit build and does NOT fit this quant — see
    # plans/2026-12-09_qwen4-35b-a3b-trial.md.
    # Sampling = model card, THINKING ON (off/low/high/xhigh levels). The
    # thinking-off set is different (t 0.7 / top_p 0.80 / top_k 20 /
    # presence_penalty 1.5) and is not pinned here. The template 400s on
    # "medium" and 500s if reasoning_effort is nested in chat_template_kwargs —
    # `reasoning_efforts` below is what the proxy normalizes against.
    # Vendor: DeepSWE v1.1 61.8, Terminal-Bench 4.1 21.2, BFCL v3 0.868 (no
    # SWE-bench Verified number, so that field stays None rather than borrowed).
    "Qwen4-35B-A3B-UD-IQ3_XXS": ModelProfile(
        name="Qwen4-35B-A3B-UD-IQ3_XXS",
        family="Qwen4",
        quant="UD-IQ3_XXS",
        file_size_gb=28.73,  # 17.21 weights (shard 1) + 11.52 engram (shard 2)
        vram_required_gb=18.2,  # MEASURED incremental 17.77 GiB @131072 + cushion
        context_tokens=131072,  # ~170K is the arithmetic ceiling; see comment
        context_budget=110000,  # TieredCompact at 75% -> ~82K prompts, inside
        # the range probed for tool-call shape (104K held, needle at 117K).
        architecture="moe",
        active_params_b=3.0,
        swe_bench_verified=None,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto",
                    "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
                    # keep the 20B engram out of VRAM: rows are read on demand
                    "--lazy-mode", "on",
                    "--spec-type", "draft-mtp", "--spec-draft-n-max", "2",
                    "-ub", "128"],
        llama_build="main",  # qwen4exp landed upstream (#33626); dspine predates it
        reasoning_efforts=("off", "low", "high", "xhigh"),
    ),
    # Same Qwen4 target with an external DFlash2 drafter (RadixArk 5-layer
    # block drafter, Q8_0, 431 MB) instead of the in-GGUF MTP head. The MTP
    # flags must not be repeated here: launcher adds -md + --spec-type
    # draft-dflash2 from the DRAFTERS entry. MEASURED 2026-12-17: process
    # VRAM 18,600 MiB vs 18,960 for MTP (smaller because the MTP head is no
    # longer loaded); warmed decode ~222 vs ~142-155 tok/s on a 256-token
    # code prompt. Gate = 17.8 target-without-MTP + 0.4 drafter = 18.2.
    "Qwen4-35B-A3B-UD-IQ3_XXS-dflash2": ModelProfile(
        name="Qwen4-35B-A3B-UD-IQ3_XXS-dflash2",
        family="Qwen4",
        quant="UD-IQ3_XXS + DFlash2 Q8_0",
        file_size_gb=28.73 + 0.43,
        vram_required_gb=17.8,  # target shards without MTP head; +0.4 drafter
        context_tokens=131072,
        context_budget=110000,
        architecture="moe",
        active_params_b=3.0,
        swe_bench_verified=None,
        sampling={"temperature": 1.0, "top_k": 20, "top_p": 0.95},
        boot_flags=["--jinja", "--flash-attn", "auto",
                    "-ctk", "q8_0", "-ctv", "q8_0", "-np", "1",
                    "--lazy-mode", "on",
                    "-ub", "128"],
        drafter="Qwen4-35B-A3B-DFlash2-Q8_0",
        spec_n_max=7,  # block_size 8 = anchor + 7 proposals
        llama_build="main",
        reasoning_efforts=("off", "low", "high", "xhigh"),
    ),
}
# fmt: on


def get_profile(model_name: str) -> ModelProfile | None:
    """Look up a model profile by name (exact or fuzzy)."""
    if model_name in PROFILES:
        return PROFILES[model_name]
    # Fuzzy match: check if the name is a substring
    for key, profile in PROFILES.items():
        if model_name in key or key in model_name:
            return profile
    return None


def list_profiles() -> list[ModelProfile]:
    """Return all profiles with the shipped default (Qwen4) first."""
    order = {
        "Qwen4-35B-A3B-UD-IQ3_XXS-dflash2": 0,  # default since 2026-12-17
        "Qwen4-35B-A3B-UD-IQ3_XXS": 1,          # MTP sibling
        "Qwen3.8-27B-pi-adapted": 2,    # previous default
        "Qwen3.5-9B-UD-Q4_K_XL": 3,
        "gemma-4-26B-A4B-it-qat-UD-Q4_K_XL": 4,
    }
    return sorted(PROFILES.values(), key=lambda p: (order.get(p.name, 99), p.vram_required_gb))
