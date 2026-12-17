# Managing the cg-owned llama.cpp Server

coding-guardrails ships its **own** llama.cpp server so every user runs the
same, reproducible inference stack — no LM Studio, no manual flag guessing.
The pin is chosen to include critical fixes (notably the Gemma 4 tool-call
grammar fix, llama.cpp #21680, which older bundled binaries lack).

All artifacts live under one XDG-aware directory:

```
~/.local/share/coding-guardrails/
├── llama.cpp/                  pinned git checkout for the "main" flavor (b13382, 6d44fea7e)
├── llama.cpp-dspine/           pinned checkout for the "dspine" flavor (4703b7d6)
│   └── build/bin/llama-server  the compiled binary (per flavor)
├── models/                     cg-owned GGUF cache (primary search path)
└── run/
    ├── llama-server.pid
    └── llama-server.log
```

## Commands

```bash
coding-guardrails server version    # pinned vs installed vs binary version
coding-guardrails server build      # clone (if needed) + cmake build
coding-guardrails server download <model>   # fetch GGUF into cg cache
coding-guardrails server start -m <model>   # launch llama-server (:8080)
coding-guardrails server status     # running? version? listening?
coding-guardrails server stop       # SIGTERM the running server
```

> Shorthand: these docs use `coding-guardrails server ...`. The installed
> binary is `coding-guardrails`; alias it (`alias cg=coding-guardrails`)
> if you prefer `cg server ...`.

## First-time setup

```bash
# 1. Build (CUDA auto-detected; ~20-40 min first time, incremental after)
coding-guardrails server build

# 2. Download the default model (Qwen4-35B-A3B + DFlash2 drafter —
#    measured 150/150 completion / 150/150 accuracy; two GGUF shards ~29 GB
#    plus the 431 MB DFlash2 Q8_0 drafter)
coding-guardrails server download Qwen4-35B-A3B-UD-IQ3_XXS-dflash2

# 3. Start the backend (default profile is Qwen4-35B-A3B-UD-IQ3_XXS-dflash2)
coding-guardrails server start --model Qwen4-35B-A3B-UD-IQ3_XXS-dflash2

# 4. Start the proxy on top of it
coding-guardrails serve \
  --backend-url http://localhost:8080 \
  --model Qwen4-35B-A3B-UD-IQ3_XXS-dflash2 \
  --port 8081
```

## Build options

```bash
coding-guardrails server build --cpu        # force CPU-only (skip CUDA)
coding-guardrails server build --cuda       # force CUDA on
coding-guardrails server build -j 8         # limit parallel jobs
```

The build auto-detects CUDA (`nvcc` or `/usr/local/cuda*`) and uses Ninja if
available. Re-running `build` updates to the pinned commit incrementally.

## Updating the pin

Pins live in `src/coding_guardrails/server/version.py` (`BUILDS`: one
`BuildSpec` per flavor; `PINNED_*` mirror the default `main` flavor). To move
a flavor to a newer llama.cpp:

1. Bump that flavor's `commit` (and update its `note`).
2. Confirm the fix commits you need are ancestors of the new SHA.
3. `coding-guardrails server build --flavor <name>` re-checks out and rebuilds.

Two flavors are built:

- **`main`** — `github.com/ggml-org/llama.cpp.git` at **`6d44fea7e`** (tag
  `b13382`, 2026-12-16): upstream master with the Qwen4 DFlash2
  `target_feature_tap` fix (#33695). Loads Qwen4, Inkling 2 Mini, Flint, LFM3,
  Gemma 4, Qwen3.5/3.6/3.8.
- **`dspine`** — `github.com/Ajay9o9/llama.cpp.git` at **`4703b7d6`**
  (2026-11-21): upstream master plus the DSpine draft commit. Required by the
  Qwen3.8-27B profiles; predates Qwen4. Delete this flavor once DSpine lands
  upstream (PR #31941).

A rebuild of an existing tree with a changed `CMAKE_CUDA_COMPILER` can make
CMake reset its cache and drop `-DGGML_CUDA=ON`; `cg server status` shows the
binary commit, and the llama-server startup log must not say "no usable GPU
found". If that happens, run `coding-guardrails server build --flavor <name>`
again (the cache now has the compiler path, so `GGML_CUDA` is preserved and
CUDA recompiles).

## Start options

```bash
coding-guardrails server start -m <model> \
  --ctx 32768        # override context window (default: profile max)
  --ngl 99           # GPU layers (default 99 = all)
  --port 8080 \
  --wait             # block until /health responds
  --temp 0.7         # extra flags passed verbatim to llama-server
```

Flags come from the model's profile (`models/profiles.py` `boot_flags`), so
the q8 KV cache (`-ctk q8_0 -ctv q8_0`), `--jinja`, sampling, etc. are applied
automatically. Anything after `--` is forwarded verbatim.

### Speculative decoding drafters

A profile can name a draft model (`ModelProfile.drafter`, keyed into
`server/sources.py` `DRAFTERS`). The launcher then appends the full speculative
decoding argv automatically:

```
-md <drafter.gguf> --spec-type <type> --spec-draft-n-max <n>
--spec-draft-ngl 99 --spec-draft-type-k q8_0 --spec-draft-type-v q8_0
```

`cg server download <profile>` fetches the drafter alongside the target model.
If the drafter GGUF is missing, the launcher logs a warning and boots the
target **without** speculation rather than failing — the always-on tier must not
depend on an optional speed artifact. A `DRAFTERS[...]` entry may also declare
`sha256` and `kv_patch`: `download_drafter` checks the checksum and repairs
missing/incorrect metadata keys via `server/gguf_kv.py` before launch (the Qwen4
DFlash2 Q8_0 conversion predates `b13382` and omits
`dflash.target_feature_tap=attn_input`; without the patch acceptance collapses
from 0.575 to 0.372).

Two VRAM details matter: the drafter's own allowance (`DRAFTERS[...].vram_gb`)
is added to the profile's gate, and a drafter costs roughly one copy of a hybrid
model's recurrent state per drafted token (Qwen3.8-27B: ~150 MB each), so a
long `--spec-draft-n-max` eats context budget. `spec_n_max` on the profile
overrides the drafter's default.

The server runs detached (own process group) and survives the CLI exiting. Its
PID and combined stdout/stderr live under `run/`.

## Decoupling from LM Studio

The model registry (`models/registry.py`) searches the cg cache **first**;
LM Studio and HuggingFace caches are kept as **read-only fallbacks** so an
existing install keeps working. A clean cg user never needs them:

```python
# registry search order
1. ~/.local/share/coding-guardrails/models   # cg-owned (primary)
2. ~/.cache/lm-studio/models                 # fallback
3. ~/.cache/huggingface/hub                  # fallback
```

If a model is found in the cg cache, the fallbacks are ignored for it.

## Bringing your own llama-server

Already running a llama-server (or any OpenAI-compatible backend)? Skip
`server build/start` entirely and point the proxy at it:

```bash
coding-guardrails serve \
  --backend-url http://localhost:8080 \
  --model <your-model-name> \
  --port 8081
```

The proxy is backend-agnostic; it only needs an OpenAI `/v1` API. Note that
older llama.cpp builds may not include the Gemma 4 tool-call fix — use the
cg-owned build for Gemma models.
