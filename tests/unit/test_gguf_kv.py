"""Tests for the stdlib-only GGUF metadata KV patcher."""

from __future__ import annotations

import struct
from pathlib import Path

from coding_guardrails.server.gguf_kv import ensure_string_kv, read_string_kv


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(key: str, value: str) -> bytes:
    return _str(key) + struct.pack("<I", 8) + _str(value)


def _minimal_gguf(monkeypatch_path: Path, payload: bytes = b"tensor-data") -> Path:
    # 0 tensors, two string KVs, then padding + payload
    header = b"GGUF" + struct.pack("<I", 3)
    header += struct.pack("<QQ", 0, 2)
    header += _kv_str("general.architecture", "dflash")
    header += _kv_str("tokenizer.ggml.pre", "qwen35")
    header += b"\0" * ((-len(header)) % 32)
    monkeypatch_path.write_bytes(header + payload)
    return monkeypatch_path


def test_reads_existing_string_kv(tmp_path: Path) -> None:
    path = _minimal_gguf(tmp_path / "m.gguf")
    kv = read_string_kv(path)
    assert kv["general.architecture"] == "dflash"
    assert kv["tokenizer.ggml.pre"] == "qwen35"


def test_adds_and_replaces_string_kv_preserving_payload(tmp_path: Path) -> None:
    path = _minimal_gguf(tmp_path / "m.gguf")
    changed = ensure_string_kv(
        path,
        {
            "dflash.target_feature_tap": "attn_input",
            "tokenizer.ggml.pre": "qwen4",
        },
    )
    assert changed is True
    kv = read_string_kv(path)
    assert kv["dflash.target_feature_tap"] == "attn_input"
    assert kv["tokenizer.ggml.pre"] == "qwen4"
    # the data section (everything after aligned tensor-info end) survives
    raw = path.read_bytes()
    assert raw.endswith(b"tensor-data")


def test_idempotent_second_call_does_not_rewrite(tmp_path: Path) -> None:
    path = _minimal_gguf(tmp_path / "m.gguf")
    updates = {"dflash.target_feature_tap": "attn_input"}
    assert ensure_string_kv(path, updates) is True
    before = path.read_bytes()
    assert ensure_string_kv(path, updates) is False
    assert path.read_bytes() == before
