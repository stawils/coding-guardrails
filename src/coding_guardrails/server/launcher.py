"""Launch / stop / inspect the cg-owned llama-server.

The server runs detached (own process group) so it survives the CLI exiting.
Its PID and a combined stdout/stderr log live under ``server run_dir``.
"""

from __future__ import annotations

import logging
import os
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

from coding_guardrails.models.profiles import get_profile
from coding_guardrails.models import registry
from coding_guardrails.server.paths import (
    binary_path,
    log_file,
    models_dir,
    pid_file,
    run_dir,
)
from coding_guardrails.server.version import DEFAULT_FLAVOR, get_build

logger = logging.getLogger("coding_guardrails.server.launcher")


def profile_flavor(profile: object) -> str:
    """The llama.cpp build flavor a profile needs (default ``main``)."""
    return getattr(profile, "llama_build", DEFAULT_FLAVOR) or DEFAULT_FLAVOR


def flavor_for_profile_name(profile_name: str) -> str:
    """Flavor for a profile name, raising KeyError for unknown profiles."""
    profile = get_profile(profile_name)
    if profile is None:
        raise KeyError(f"unknown model profile: {profile_name!r}")
    return profile_flavor(profile)


@dataclass(frozen=True)
class ServerStatus:
    """Snapshot of the server's state."""

    running: bool
    pid: int | None
    binary_present: bool
    binary_version: str | None
    flavor: str = DEFAULT_FLAVOR


def _read_pid() -> int | None:
    pf = pid_file()
    if not pf.exists():
        return None
    try:
        return int(pf.read_text().strip())
    except (ValueError, OSError):
        return None


def _is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def is_running() -> bool:
    """True if the recorded PID is a live process."""
    pid = _read_pid()
    return pid is not None and _is_alive(pid)


def _clear_stale_pid() -> None:
    pf = pid_file()
    if pf.exists():
        try:
            pf.unlink()
        except OSError:
            pass


def _resolve_model(profile_name: str) -> Path:
    """Locate the model GGUF for a profile name (cg cache first)."""
    from coding_guardrails.models.registry import find_model

    path = find_model(profile_name)
    if path is None:
        profile = get_profile(profile_name)
        hint = f"Profile {profile_name!r} is unknown." if profile is None else ""
        raise FileNotFoundError(
            f"No GGUF found for model {profile_name!r}. {hint}\n"
            f"Try: cg server download {profile_name}"
        )
    return path


def _find_mmproj(model_path: Path) -> Path | None:
    """Locate a vision projector (mmproj-*.gguf) sitting next to the model.

    Multimodal models (e.g. Qwen3.8-27B) ship the text GGUF plus a projector
    in the same repo/cache dir. Attaching it makes the backend vision-capable
    so the proxy's image captioning can actually see images.
    """
    if not model_path.parent.exists():
        return None
    for candidate in sorted(model_path.parent.glob("mmproj-*.gguf")):
        return candidate
    return None


def drafter_path(repo_id: str, filename: str) -> Path:
    """Where a drafter GGUF lives in cg's cache (mirrors download.target_path)."""
    return models_dir() / repo_id.split("/")[-1] / filename


def _resolve_drafter(repo_id: str, filename: str) -> Path | None:
    """Find a drafter GGUF: its cg-cache slot first, then the read-only fallbacks."""
    expected = drafter_path(repo_id, filename)
    if expected.exists():
        return expected
    for cache_dir in registry.FALLBACK_CACHE_DIRS:
        if not cache_dir.exists():
            continue
        for candidate in cache_dir.rglob(filename):
            return candidate
    return None


def _drafter_argv(profile, *, ngl: int) -> list[str]:
    """Speculative-decoding flags for a profile that declares a drafter.

    A missing drafter GGUF is a warning, not a failure: the backend still
    serves the target model, just without speculation. Refusing to boot the
    always-on backend because an optional speed artifact is absent would take
    the whole tier down.
    """
    from coding_guardrails.server.sources import get_drafter

    spec = get_drafter(profile.drafter)
    if spec is None:
        logger.warning(
            "profile %r references unknown drafter %r — serving without "
            "speculative decoding",
            profile.name,
            profile.drafter,
        )
        return []
    path = _resolve_drafter(spec.repo_id, spec.filename)
    if path is None:
        logger.warning(
            "drafter GGUF %s not found — serving %r without speculative "
            "decoding. Run: cg server download %s",
            spec.filename,
            profile.name,
            profile.name,
        )
        return []
    n_max = profile.spec_n_max or spec.n_max
    logger.info("Speculative decoding: %s (drafts %d)", spec.filename, n_max)
    return [
        "-md",
        str(path),
        "--spec-type",
        spec.spec_type,
        "--spec-draft-n-max",
        str(n_max),
        "--spec-draft-ngl",
        str(ngl),
        "--spec-draft-type-k",
        "q8_0",
        "--spec-draft-type-v",
        "q8_0",
    ]


def lora_path(repo_id: str, filename: str) -> Path:
    """Where a LoRA adapter GGUF lives in cg's cache (mirrors download)."""
    return models_dir() / repo_id.split("/")[-1] / filename


def _resolve_lora(repo_id: str, filename: str) -> Path | None:
    """Find a LoRA GGUF: its cg-cache slot first, then the read-only fallbacks."""
    expected = lora_path(repo_id, filename)
    if expected.exists():
        return expected
    for cache_dir in registry.FALLBACK_CACHE_DIRS:
        if not cache_dir.exists():
            continue
        for candidate in cache_dir.rglob(filename):
            return candidate
    return None


def _lora_argv(profile) -> list[str]:
    """``--lora`` flags for a profile that declares an adapter.

    A missing adapter is a warning, not a failure — same policy as the drafter,
    because a dead always-on tier is worse than a serving-but-unadapted one.
    The warning is deliberately explicit that behaviour is now the *base*
    model's: silently serving the wrong model is the failure mode that matters
    here, since picking this profile is a request for the adapted behaviour.
    """
    from coding_guardrails.server.sources import get_lora

    source = get_lora(profile.lora)
    if source is None:
        logger.warning(
            "profile %r references unknown LoRA %r — serving the BASE model "
            "without the adapter",
            profile.name,
            profile.lora,
        )
        return []
    path = _resolve_lora(source.repo_id, source.filename)
    if path is None:
        logger.warning(
            "LoRA GGUF %s not found — serving %r as the BASE model, WITHOUT "
            "the adapter. Run: cg server download %s",
            source.filename,
            profile.name,
            profile.name,
        )
        return []
    logger.info("LoRA adapter: %s", source.filename)
    return ["--lora", str(path)]


def build_argv(
    profile_name: str,
    *,
    model_path: Path | None = None,
    ctx: int | None = None,
    ngl: int = 99,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: list[str] | None = None,
) -> list[str]:
    """Assemble the llama-server argv from a profile.

    Args:
        profile_name: key in PROFILES.
        model_path: override model resolution.
        ctx: context window (default: profile.context_tokens).
        ngl: GPU layers (default: 99 = all).
        host/port: bind address (loopback by default; the proxy is the only
            intended client, so there is no reason to accept off-host traffic).
        extra: additional raw flags appended verbatim.
    """
    profile = get_profile(profile_name)
    if profile is None:
        raise KeyError(f"unknown model profile: {profile_name!r}")
    gguf = model_path if model_path is not None else _resolve_model(profile_name)
    flavor = profile_flavor(profile)

    argv = [
        str(binary_path(flavor)),
        "-m",
        str(gguf),
        "-c",
        str(ctx or profile.context_tokens),
        "-ngl",
        str(ngl),
        "--host",
        host,
        "--port",
        str(port),
    ]
    argv.extend(profile.boot_flags)
    # Auto-attach a vision projector if one ships next to the model (multimodal
    # backends — Qwen3.8-27B etc.). Placed before user extras so an explicit
    # --mmproj in `extra` can override.
    mmproj = _find_mmproj(gguf)
    if mmproj is not None:
        argv += ["--mmproj", str(mmproj)]
    if getattr(profile, "drafter", None):
        argv += _drafter_argv(profile, ngl=ngl)
    if getattr(profile, "lora", None):
        argv += _lora_argv(profile)
    if extra:
        argv.extend(extra)
    return argv


def start(
    profile_name: str,
    *,
    ctx: int | None = None,
    ngl: int = 99,
    host: str = "127.0.0.1",
    port: int = 8080,
    extra: list[str] | None = None,
    detach: bool = True,
) -> int:
    """Launch llama-server. Returns the PID.

    Args:
        detach: if True (default), the server runs in its own process group so
            it outlives the CLI. If False, the caller is responsible for the
            child (used by tests).
    """
    flavor = flavor_for_profile_name(profile_name)
    binary = binary_path(flavor)
    if not binary.exists():
        raise FileNotFoundError(
            f"llama-server binary not built for the {flavor!r} flavor ({binary}). "
            f"Run: cg server build --flavor {flavor}"
        )
    if is_running():
        raise RuntimeError(
            f"server already running (pid {_read_pid()}). Run: cg server stop"
        )

    run_dir().mkdir(parents=True, exist_ok=True)
    argv = build_argv(
        profile_name,
        ctx=ctx,
        ngl=ngl,
        host=host,
        port=port,
        extra=extra,
    )
    logger.info("Launch: %s", " ".join(argv))

    log_handle = log_file().open("a", buffering=1)
    log_handle.write(f"\n=== cg server start {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
    log_handle.write(" ".join(argv) + "\n")
    log_handle.flush()

    popen_kwargs: dict = {
        "stdout": log_handle,
        "stderr": subprocess.STDOUT,
        "stdin": subprocess.DEVNULL,
    }
    if detach:
        popen_kwargs["start_new_session"] = True

    proc = subprocess.Popen(argv, **popen_kwargs)
    pid_file().write_text(f"{proc.pid}\n", encoding="utf-8")
    logger.info("Started pid %d -> %s", proc.pid, log_file())
    return proc.pid


def stop(timeout: float = 10.0) -> bool:
    """SIGTERM the running server. Returns True if it stopped."""
    pid = _read_pid()
    if pid is None or not _is_alive(pid):
        _clear_stale_pid()
        return False
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        _clear_stale_pid()
        return False

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _is_alive(pid):
            _clear_stale_pid()
            return True
        time.sleep(0.2)
    # Still alive: escalate.
    try:
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    _clear_stale_pid()
    return True


def status(flavor: str | None = None) -> ServerStatus:
    """Return a snapshot of server + binary state for one flavor."""
    from coding_guardrails.server.version import binary_version

    name = flavor or DEFAULT_FLAVOR
    binary = binary_path(name)
    pid = _read_pid()
    running = pid is not None and _is_alive(pid)
    if pid and not running:
        _clear_stale_pid()
        pid = None
    return ServerStatus(
        running=running,
        pid=pid,
        binary_present=binary.exists(),
        binary_version=binary_version(name) if binary.exists() else None,
        flavor=name,
    )


def flavor_report() -> list[dict]:
    """Per-flavor build state, for ``cg server status``.

    One row per flavor: what it is pinned to, what is checked out, whether the
    binary exists, and whether the checkout still matches the pin.
    """
    from coding_guardrails.server.version import (
        BUILDS,
        binary_version,
        installed_commit,
        is_up_to_date,
    )

    rows: list[dict] = []
    for name, spec in BUILDS.items():
        binary = binary_path(name)
        rows.append(
            {
                "flavor": name,
                "note": spec.note,
                "pinned": spec.short,
                "installed": (installed_commit(name) or "")[:8],
                "up_to_date": is_up_to_date(name),
                "binary_present": binary.exists(),
                "binary_path": binary,
                "binary_version": binary_version(name) if binary.exists() else None,
            }
        )
    return rows
