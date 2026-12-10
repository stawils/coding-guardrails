"""Build llama.cpp from a pinned commit into cg's data directory.

Reproducible: every user gets the same binary (same commit, same flags). CUDA
is auto-detected; pass ``--cpu`` to force a CPU-only build. Each build *flavor*
(see ``server/version.py`` BUILDS) gets its own source tree, build dir and pin
record, so a pin move for one model class never disturbs the other.
"""

from __future__ import annotations

import logging
import os
import shutil
import subprocess
from pathlib import Path

from coding_guardrails.server.paths import (
    binary_path,
    build_dir,
    pin_file,
    run_dir,
    source_dir,
)
from coding_guardrails.server.version import BuildSpec, get_build

logger = logging.getLogger("coding_guardrails.server.build")


def _detect_cuda() -> bool:
    """True if a CUDA toolkit looks usable."""
    if shutil.which("nvcc"):
        return True
    local = Path("/usr/local")
    if (local / "cuda").exists():
        return True
    return any(p.name.startswith("cuda-") for p in local.glob("cuda-*"))


def _cuda_compiler(root: Path | None = None) -> Path | None:
    """Path to ``nvcc``: PATH first, then the conventional toolkit locations.

    A detected toolkit is not the same as a *visible* compiler: systemd units,
    CI runners and cron have a bare PATH, where ``/usr/local/cuda/bin`` is
    missing and CMake then fails with "No CMAKE_CUDA_COMPILER could be found"
    even though ``_detect_cuda()`` said yes. Resolving the path here and passing
    it explicitly makes the build work in both environments.
    """
    found = shutil.which("nvcc")
    if found:
        return Path(found)
    local = root or Path("/usr/local")
    candidates = [local / "cuda" / "bin" / "nvcc"]
    candidates += sorted(p / "bin" / "nvcc" for p in local.glob("cuda-*"))
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _clone_or_update(src: Path, spec: BuildSpec) -> None:
    """Ensure ``src`` is a shallow checkout at ``spec.commit``.

    The origin URL is re-pointed on every run, so a checkout cloned before a
    flavor moved to a different repo (e.g. upstream → the DSpine fork) picks up
    the new remote instead of failing to fetch an unknown commit.
    """
    if (src / ".git").exists():
        logger.info("Updating %s checkout -> %s", spec.flavor, spec.short)
        subprocess.run(
            ["git", "-C", str(src), "remote", "set-url", "origin", spec.repo],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(src), "fetch", "--depth", "1", "origin", spec.commit],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(src), "checkout", "FETCH_HEAD"], check=True
        )
        return

    src.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Cloning llama.cpp (%s, %s) -> %s", spec.flavor, spec.short, src)
    subprocess.run(["git", "init", str(src)], check=True)
    subprocess.run(
        ["git", "-C", str(src), "remote", "add", "origin", spec.repo], check=True
    )
    subprocess.run(
        ["git", "-C", str(src), "fetch", "--depth", "1", "origin", spec.commit],
        check=True,
    )
    subprocess.run(["git", "-C", str(src), "checkout", "FETCH_HEAD"], check=True)


def build(
    flavor: str | None = None,
    force_cuda: bool | None = None,
    jobs: int | None = None,
) -> Path:
    """Clone/update + configure + build llama-server for one flavor.

    Args:
        flavor: key into ``version.BUILDS`` (default: ``main``).
        force_cuda: override detection. True=force CUDA on, False=CPU only,
            None=auto-detect.
        jobs: parallel build jobs (default: CPU count).

    Returns:
        Path to the compiled binary.

    Raises:
        RuntimeError: if the build completes but the binary is missing.
        subprocess.CalledProcessError: if any git/cmake step fails.
    """
    spec = get_build(flavor)
    run_dir().mkdir(parents=True, exist_ok=True)
    src = source_dir(spec.flavor)

    _clone_or_update(src, spec)

    bdir = build_dir(spec.flavor)
    bdir.mkdir(parents=True, exist_ok=True)

    use_cuda = _detect_cuda() if force_cuda is None else force_cuda

    configure = [
        "cmake",
        "-B",
        str(bdir),
        "-S",
        str(src),
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_BUILD_TOOLS=ON",
    ]
    cuda_env = dict(os.environ)
    if use_cuda:
        configure.append("-DGGML_CUDA=ON")
        compiler = _cuda_compiler()
        if compiler is not None:
            configure.append(f"-DCMAKE_CUDA_COMPILER={compiler}")
            cuda_env.setdefault("CUDACXX", str(compiler))
        logger.info("CUDA: ON (nvcc: %s)", compiler or "not found — letting CMake search")
    else:
        logger.info("CUDA: OFF (CPU-only build)")
    if shutil.which("ninja"):
        configure.append("-GNinja")

    logger.info("Configure: %s", " ".join(configure))
    subprocess.run(configure, check=True, env=cuda_env)

    n = jobs or max(1, os.cpu_count() or 4)
    build_cmd = [
        "cmake",
        "--build",
        str(bdir),
        "--config",
        "Release",
        "-j",
        str(n),
    ]
    logger.info("Build: %s", " ".join(build_cmd))
    # Stream build output (cmake/ninja progress) to the caller's stdout.
    subprocess.run(build_cmd, check=True, env=cuda_env)

    binary = binary_path(spec.flavor)
    if not binary.exists():
        raise RuntimeError(f"build finished but binary not found at {binary}")
    binary.chmod(0o755)

    pin_file(spec.flavor).write_text(f"{spec.commit}\n", encoding="utf-8")
    logger.info("OK: llama-server (%s, %s) at %s", spec.flavor, spec.short, binary)
    return binary
