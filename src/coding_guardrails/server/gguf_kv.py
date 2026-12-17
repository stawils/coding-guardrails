"""Minimal, stdlib-only GGUF metadata KV patcher.

Some upstream GGUF conversions predate a schema key the runtime needs
(Qwen4's DFlash2 drafter needs ``dflash.target_feature_tap=attn_input``;
without it llama.cpp silently falls back to the layer-input tap and the
draft acceptance collapses). The tensor payload is fine — only metadata is
missing — so we can repair the header instead of asking for a re-conversion.

GGUF layout (v2/v3):

    magic | version u32 | n_tensors u64 | n_kv u64
    n_kv × (key str, type u32, value)
    n_tensors × tensor_info
    padding to general.alignment (default 32)
    tensor data

Tensor-info offsets are relative to the start of the data section, so
rewriting the header (and shifting everything after it) while preserving
the data section bytes leaves the tensors valid.
"""

from __future__ import annotations

import mmap
import os
import struct
from pathlib import Path

_STR = 8
_FIXED_SIZES = {
    0: 1, 1: 1, 7: 1,
    2: 2, 3: 2,
    4: 4, 5: 4, 6: 4,
    10: 8, 11: 8, 12: 8,
}


def _read_string(buf, off: int) -> tuple[str, int]:
    n = struct.unpack_from("<Q", buf, off)[0]
    off += 8
    return bytes(buf[off : off + n]).decode("utf-8"), off + n


def _skip_value(buf, off: int, vtype: int) -> int:
    size = _FIXED_SIZES.get(vtype)
    if size is not None:
        return off + size
    if vtype == _STR:
        n = struct.unpack_from("<Q", buf, off)[0]
        return off + 8 + n
    if vtype == 9:  # array
        etype = struct.unpack_from("<I", buf, off)[0]
        count = struct.unpack_from("<Q", buf, off + 4)[0]
        off += 12
        esize = _FIXED_SIZES.get(etype)
        if esize is not None:
            return off + esize * count
        if etype == _STR:
            for _ in range(count):
                n = struct.unpack_from("<Q", buf, off)[0]
                off += 8 + n
            return off
        raise ValueError(f"unsupported GGUF array element type {etype}")
    raise ValueError(f"unsupported GGUF metadata value type {vtype}")


def _skip_tensor_info(buf, off: int) -> int:
    _, off = _read_string(buf, off)
    ndims = struct.unpack_from("<I", buf, off)[0]
    off += 4 + 8 * ndims
    return off + 4 + 8  # ggml type + offset


def read_string_kv(path: str | Path) -> dict[str, str]:
    """Return the string-valued metadata of a GGUF at ``path``."""
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:4] != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        n_kv = struct.unpack_from("<Q", mm, 16)[0]
        off = 24
        out: dict[str, str] = {}
        for _ in range(n_kv):
            key, off = _read_string(mm, off)
            vtype = struct.unpack_from("<I", mm, off)[0]
            off += 4
            if vtype == _STR:
                val, off = _read_string(mm, off)
                out[key] = val
            else:
                off = _skip_value(mm, off, vtype)
        return out


def ensure_string_kv(path: str | Path, updates: dict[str, str]) -> bool:
    """Add or replace string metadata keys in a GGUF header, in place.

    Returns True when the file was rewritten, False when every requested key
    already had the requested value.
    """
    path = Path(path)
    with open(path, "rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        if mm[:4] != b"GGUF":
            raise ValueError(f"not a GGUF file: {path}")
        n_tensors = struct.unpack_from("<Q", mm, 8)[0]
        n_kv = struct.unpack_from("<Q", mm, 16)[0]

        off = 24
        entries: list[tuple[str, int, int, int, int]] = []
        current: dict[str, str] = {}
        alignment = 32
        for _ in range(n_kv):
            start = off
            key, off = _read_string(mm, off)
            vtype = struct.unpack_from("<I", mm, off)[0]
            off += 4
            val_off = off
            off = _skip_value(mm, off, vtype)
            entries.append((key, vtype, val_off, start, off))
            if vtype == _STR:
                n = struct.unpack_from("<Q", mm, val_off)[0]
                current[key] = bytes(mm[val_off + 8 : val_off + 8 + n]).decode("utf-8")
            elif key == "general.alignment":
                alignment = struct.unpack_from("<I", mm, val_off)[0]

        changed = any(current.get(k) != v for k, v in updates.items())
        if not changed:
            return False

        infos_start = off
        for _ in range(n_tensors):
            off = _skip_tensor_info(mm, off)
        infos_end = off
        old_data_start = ((infos_end + alignment - 1) // alignment) * alignment

        kv_out = bytearray()
        seen: set[str] = set()
        for key, vtype, val_off, start, end in entries:
            if key in updates and vtype == _STR:
                val = updates[key].encode("utf-8")
                kb = key.encode("utf-8")
                kv_out += struct.pack("<Q", len(kb)) + kb
                kv_out += struct.pack("<I", _STR)
                kv_out += struct.pack("<Q", len(val)) + val
                seen.add(key)
            else:
                kv_out += bytes(mm[start:end])
        for key, val in updates.items():
            if key in seen:
                continue
            kb = key.encode("utf-8")
            vb = val.encode("utf-8")
            kv_out += struct.pack("<Q", len(kb)) + kb
            kv_out += struct.pack("<I", _STR)
            kv_out += struct.pack("<Q", len(vb)) + vb

        new_n_kv = n_kv + sum(1 for key in updates if key not in current)
        header = bytearray(mm[:8])
        header += struct.pack("<QQ", n_tensors, new_n_kv)
        header += kv_out
        header += bytes(mm[infos_start:infos_end])
        header += b"\0" * ((-len(header)) % alignment)

        tmp = path.with_suffix(path.suffix + ".tmp")
        try:
            with open(tmp, "wb") as out:
                out.write(header)
                # Stream the original tensor payload from its aligned start.
                pos = old_data_start
                remaining = len(mm) - pos
                while remaining > 0:
                    chunk = mm[pos : pos + min(remaining, 8 * 1024 * 1024)]
                    out.write(chunk)
                    pos += len(chunk)
                    remaining -= len(chunk)
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink()
    return True
