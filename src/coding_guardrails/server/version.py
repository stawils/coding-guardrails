"""Pinned llama.cpp builds ("flavors").

Two model classes need two different llama.cpp trees, because one of them needs
a patch that is not upstream yet:

* ``main``   — upstream ggml-org master. Loads Qwen4 (``qwen4exp``), Inkling 2
  Mini, Flint, LFM3, Gemma 4, Qwen3.5/3.6/3.8 … everything stock llama.cpp
  knows.
* ``dspine`` — the Ajay9o9 fork: ggml-org master 2026-11-21 **plus** the DSpine
  speculative-decoding commit (Tencent Hunyuan, arXiv 2609.36173). Required by
  the Qwen3.8-27B profiles, whose ``--spec-type draft-dflash`` exists only
  there. It predates Qwen4, so it cannot load Qwen4.

A model profile names its flavor (``ModelProfile.llama_build``); the launcher
picks the matching binary. Bumping one flavor never touches the other.

Updating a flavor: bump its ``commit``, confirm the desired fix commits are
ancestors, then ``cg server build --flavor <name>`` re-checks out and rebuilds.
"""

from __future__ import annotations

import logging
import subprocess
from dataclasses import dataclass

from coding_guardrails.server.paths import binary_path, source_dir

logger = logging.getLogger("coding_guardrails.server.version")


@dataclass(frozen=True)
class BuildSpec:
    """One llama.cpp source tree + commit that cg can build."""

    flavor: str
    repo: str
    commit: str
    note: str

    @property
    def short(self) -> str:
        return self.commit[:8]


#: Every flavor cg builds. Keyed by ``ModelProfile.llama_build``.
BUILDS: dict[str, BuildSpec] = {
    "main": BuildSpec(
        flavor="main",
        repo="https://github.com/ggml-org/llama.cpp.git",
        commit="6d44fea7edb4770532ca2e11ddb2b9cc37841959",
        note=(
            "ggml-org master at b13382 (#33695, 2026-12-16): Qwen4-35B-A3B "
            "DFlash2 target_feature_tap fix (413 commits past the #33626 "
            "Qwen4 merge, 2026-12-03). Carries every arch cg serves "
            "(gemma-4 tool-call fix, qwen35/flint/lfm3, inkling2_loop incl. "
            "the #32704 NVFP4 fix, qwen4exp) and the qwen3_coder tool parser "
            "update Qwen4's XML args rely on. No DSpine: use the 'dspine' "
            "flavor for Qwen3.8-27B."
        ),
    ),
    "dspine": BuildSpec(
        flavor="dspine",
        repo="https://github.com/Ajay9o9/llama.cpp.git",
        commit="4703b7d6ffc3a5978f9b6956ad2420052e172f8b",
        note=(
            "ggml-org master 0.9.0-dev (2026-11-21) + the DSpine commit "
            "(`dflash : add DSpine draft model support`, 474 lines: gguf "
            "tensor names, the code-bridge graph, the serial last-write "
            "refinement in src/models/dflash.cpp — no network/shell/file-write "
            "additions). Upstream PR #31941 is still open; delete this flavor "
            "the day it merges. Predates Qwen4 (#33626) by ~2 weeks."
        ),
    ),
}

#: Flavor used when a caller does not name one.
DEFAULT_FLAVOR = "main"


def get_build(flavor: str | None = None) -> BuildSpec:
    """Look up a build spec, defaulting to ``main``.

    Raises:
        KeyError: unknown flavor (the message lists the valid ones).
    """
    name = flavor or DEFAULT_FLAVOR
    spec = BUILDS.get(name)
    if spec is None:
        raise KeyError(
            f"unknown llama.cpp build flavor {name!r}; known: {sorted(BUILDS)}"
        )
    return spec


# Back-compat: the default flavor's pin, for callers that predate flavors.
PINNED_REPO = BUILDS[DEFAULT_FLAVOR].repo
PINNED_COMMIT = BUILDS[DEFAULT_FLAVOR].commit
PINNED_SHORT = BUILDS[DEFAULT_FLAVOR].short


def installed_commit(flavor: str | None = None) -> str | None:
    """Full SHA the flavor's checkout is at, or None if not a checkout."""
    src = source_dir(flavor or DEFAULT_FLAVOR)
    if not (src / ".git").exists():
        return None
    try:
        out = subprocess.run(
            ["git", "-C", str(src), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return out.stdout.strip() or None
    except (
        subprocess.CalledProcessError,
        subprocess.TimeoutExpired,
        FileNotFoundError,
    ):
        return None


def binary_version(flavor: str | None = None) -> str | None:
    """Version string the flavor's compiled binary reports, or None.

    llama-server prints a line like ``version: 9284 (afcda09d1)``.
    """
    binary = binary_path(flavor or DEFAULT_FLAVOR)
    if not binary.exists():
        return None
    try:
        out = subprocess.run(
            [str(binary), "--version"],
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None
    text = out.stdout + out.stderr
    for line in text.splitlines():
        if line.lower().startswith("version:"):
            return line.split(":", 1)[1].strip()
    # A loader error ("error while loading shared libraries") means the binary
    # exists but cannot run -- report that as broken, not as a version string.
    if "error while loading" in text or "cannot open shared object" in text:
        logger.warning("binary at %s is present but cannot run: %s", binary, text.strip()[:200])
        return None
    return text.strip()[:120] or None


def is_up_to_date(flavor: str | None = None) -> bool:
    """True if the flavor's checkout matches that flavor's pinned commit."""
    commit = installed_commit(flavor)
    return commit is not None and commit.startswith(get_build(flavor).commit)
