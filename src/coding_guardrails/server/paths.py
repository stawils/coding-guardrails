"""Filesystem layout for the cg-owned llama.cpp server stack.

All cg-managed artifacts live under one XDG-aware data directory, decoupled
from LM Studio / HuggingFace caches::

    ~/.local/share/coding-guardrails/
    |-- llama.cpp/                 git checkout, "main" build flavor
    |   `-- build/bin/llama-server the compiled binary
    |-- llama.cpp-dspine/          git checkout, "dspine" build flavor
    |-- llama.cpp.<flavor>.pin     commit each flavor was last built at
    |-- models/                    GGUF model cache (cg-owned, primary)
    `-- run/
        |-- llama-server.pid
        `-- llama-server.log

One flavor per llama.cpp source tree. "main" is upstream master; other flavors
carry a patch that is not upstream yet (see ``server/version.py`` BUILDS). A
model profile names the flavor that can load it, so a pin move for one model
class never forces a rebuild of the other.
"""

from __future__ import annotations

import os
from pathlib import Path


def data_dir() -> Path:
    """Root data directory for cg-owned artifacts (XDG_DATA_HOME aware)."""
    base = os.environ.get("XDG_DATA_HOME")
    root = Path(base) if base else Path.home() / ".local" / "share"
    return root / "coding-guardrails"


def source_dir(flavor: str = "main") -> Path:
    """Git checkout for a build flavor ("main" keeps the original path)."""
    if flavor == "main":
        return data_dir() / "llama.cpp"
    return data_dir() / f"llama.cpp-{flavor}"


def build_dir(flavor: str = "main") -> Path:
    """CMake build directory for a flavor."""
    return source_dir(flavor) / "build"


def binary_path(flavor: str = "main") -> Path:
    """The compiled llama-server binary for a flavor."""
    return build_dir(flavor) / "bin" / "llama-server"


def models_dir() -> Path:
    """cg-owned GGUF cache (primary search path).

    lm-studio / huggingface caches remain as fallbacks in the registry, but a
    cg user never needs them.
    """
    return data_dir() / "models"


def run_dir() -> Path:
    """Runtime files: PID, logs."""
    return data_dir() / "run"


def pid_file() -> Path:
    """PID file for the running llama-server."""
    return run_dir() / "llama-server.pid"


def log_file() -> Path:
    """stdout/stderr log for the running llama-server."""
    return run_dir() / "llama-server.log"


def proxy_pid_file() -> Path:
    """PID file for the managed proxy (``cg up``)."""
    return run_dir() / "proxy.pid"


def proxy_log_file() -> Path:
    """stdout/stderr log for the managed proxy."""
    return run_dir() / "proxy.log"


def pin_file(flavor: str = "main") -> Path:
    """Record of the commit this flavor was last built against."""
    return data_dir() / f"llama.cpp.{flavor}.pin"
