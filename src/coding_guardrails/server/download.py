"""Download model GGUFs into cg's own cache via huggingface_hub."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

from coding_guardrails.server.paths import models_dir
from coding_guardrails.server.sources import ModelSource, get_source

logger = logging.getLogger("coding_guardrails.server.download")


def _fetch(repo_id: str, filename: str, dest: Path) -> Path:
    """Download one GGUF into ``dest`` (skipping an existing file)."""
    if dest.exists() and dest.stat().st_size > 0:
        logger.info("Already present: %s", dest)
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError as exc:  # pragma: no cover - dep present in cg env
        raise RuntimeError(
            "huggingface_hub is required for downloads. Install it (pip install "
            "huggingface_hub) and retry."
        ) from exc

    logger.info("Downloading %s/%s -> %s", repo_id, filename, dest.parent)
    fetched = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(dest.parent),
        local_dir_use_symlinks=False,
    )
    fetched_path = Path(fetched)
    # hf_hub_download may place it under a nested local_dir layout; normalize.
    if fetched_path.resolve() != dest.resolve():
        fetched_path.replace(dest)
    logger.info("OK: %s (%.1f GB)", dest, dest.stat().st_size / 1e9)
    return dest


def drafter_target_path(drafter_id: str) -> Path:
    """Where a drafter GGUF will live in the cg cache."""
    from coding_guardrails.server.sources import get_drafter

    spec = get_drafter(drafter_id)
    if spec is None:
        raise KeyError(
            f"no download source registered for drafter {drafter_id!r}. "
            "Add an entry to server/sources.py DRAFTERS."
        )
    return models_dir() / spec.repo_id.split("/")[-1] / spec.filename


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_drafter(drafter_id: str) -> Path:
    """Download a drafter GGUF into the cg cache, applying metadata fixes."""
    from coding_guardrails.server.gguf_kv import ensure_string_kv, read_string_kv
    from coding_guardrails.server.sources import get_drafter

    spec = get_drafter(drafter_id)
    if spec is None:
        raise KeyError(f"no download source registered for drafter {drafter_id!r}.")
    path = _fetch(spec.repo_id, spec.filename, drafter_target_path(drafter_id))
    if spec.kv_patch:
        current = read_string_kv(path)
        needs_patch = any(current.get(k) != v for k, v in spec.kv_patch)
        if needs_patch:
            if spec.sha256 and _sha256(path) != spec.sha256:
                raise RuntimeError(
                    f"drafter {drafter_id!r}: sha256 mismatch for {path}; "
                    f"expected {spec.sha256}"
                )
            ensure_string_kv(path, dict(spec.kv_patch))
            logger.info("Patched drafter metadata: %s", dict(spec.kv_patch))
    return path


def target_path(profile_name: str) -> Path:
    """Where a profile's GGUF will live in the cg cache."""
    src = get_source(profile_name)
    if src is None:
        raise KeyError(
            f"no download source registered for {profile_name!r}. "
            "Add an entry to server/sources.py SOURCES."
        )
    return models_dir() / src.repo_id.split("/")[-1] / src.filename


def _download_all(profile_name: str) -> Path:
    """Fetch every file a source declares, returning the primary's path.

    Split GGUFs (``-0000N-of-0000M``) and sidecars are fetched next to the
    primary file; llama-server opens the first shard and expects the rest in
    the same directory.
    """
    src = get_source(profile_name)
    if src is None:
        raise KeyError(f"no download source registered for {profile_name!r}.")
    root = models_dir() / src.repo_id.split("/")[-1]
    primary: Path | None = None
    for relpath in src.all_files():
        dest = root / relpath
        _fetch(src.repo_id, relpath, dest)
        if primary is None:
            primary = dest
    assert primary is not None
    return primary


def lora_target_path(lora_id: str) -> Path:
    """Where a LoRA adapter GGUF will live in the cg cache."""
    from coding_guardrails.server.sources import get_lora

    source = get_lora(lora_id)
    if source is None:
        raise KeyError(
            f"no download source registered for LoRA {lora_id!r}. "
            "Add an entry to server/sources.py LORAS."
        )
    return models_dir() / source.repo_id.split("/")[-1] / source.filename


def download_lora(lora_id: str) -> Path:
    """Download a LoRA adapter GGUF into the cg cache."""
    from coding_guardrails.server.sources import get_lora

    source = get_lora(lora_id)
    if source is None:
        raise KeyError(f"no download source registered for LoRA {lora_id!r}.")
    return _fetch(source.repo_id, source.filename, lora_target_path(lora_id))


def download(profile_name: str) -> Path:
    """Download the GGUF for ``profile_name`` into the cg cache.

    If the profile declares a speculative drafter, its GGUF is fetched too —
    the launcher only enables speculation when that file is present. A declared
    LoRA adapter (``profile.lora``) is fetched as well; the target GGUF is the
    same file the base profile uses, so an adapted profile costs only the
    adapter download.

    Returns the path to the downloaded model. Re-downloads are skipped by
    huggingface_hub's cache only if its own cache is used; here we download
    directly into the cg models dir, so an existing complete file is kept.
    """
    src: ModelSource | None = get_source(profile_name)
    if src is None:
        raise KeyError(
            f"no download source registered for {profile_name!r}."
        )
    from coding_guardrails.models.profiles import get_profile

    profile = get_profile(profile_name)
    if profile is not None and profile.drafter:
        download_drafter(profile.drafter)
    if profile is not None and getattr(profile, "lora", None):
        download_lora(profile.lora)
    return _download_all(profile_name)
