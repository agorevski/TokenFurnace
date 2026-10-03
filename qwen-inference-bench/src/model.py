from __future__ import annotations

import hashlib
import json
import logging
import struct
from pathlib import Path
from typing import Any, BinaryIO

log = logging.getLogger(__name__)

GGUF_VALUE_TYPES = {
    0: "uint8", 1: "int8", 2: "uint16", 3: "int16", 4: "uint32", 5: "int32",
    6: "float32", 7: "bool", 8: "string", 9: "array", 10: "uint64", 11: "int64", 12: "float64",
}
FILE_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K_S", 12: "Q3_K_M", 13: "Q3_K_L", 14: "Q4_K_S",
    15: "Q4_K_M", 16: "Q5_K_S", 17: "Q5_K_M", 18: "Q6_K", 19: "IQ2_XXS", 20: "IQ2_XS",
    21: "Q2_K_S", 22: "IQ3_XS", 23: "IQ3_XXS", 24: "IQ1_S", 25: "IQ4_NL", 26: "IQ3_S",
    27: "IQ3_M", 28: "IQ2_S", 29: "IQ2_M", 30: "IQ4_XS", 31: "IQ1_M", 32: "BF16",
}


def _read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise EOFError("unexpected EOF while reading GGUF")
    return data


def _unpack(f: BinaryIO, fmt: str) -> Any:
    return struct.unpack("<" + fmt, _read_exact(f, struct.calcsize("<" + fmt)))[0]


def _read_str(f: BinaryIO) -> str:
    n = _unpack(f, "Q")
    return _read_exact(f, n).decode("utf-8", errors="replace")


def _read_scalar(f: BinaryIO, typ: int) -> Any:
    if typ == 0:
        return _unpack(f, "B")
    if typ == 1:
        return _unpack(f, "b")
    if typ == 2:
        return _unpack(f, "H")
    if typ == 3:
        return _unpack(f, "h")
    if typ == 4:
        return _unpack(f, "I")
    if typ == 5:
        return _unpack(f, "i")
    if typ == 6:
        return _unpack(f, "f")
    if typ == 7:
        return bool(_unpack(f, "?"))
    if typ == 8:
        return _read_str(f)
    if typ == 10:
        return _unpack(f, "Q")
    if typ == 11:
        return _unpack(f, "q")
    if typ == 12:
        return _unpack(f, "d")
    raise ValueError(f"unsupported GGUF value type {typ}")


def _read_value(f: BinaryIO, typ: int) -> Any:
    if typ != 9:
        return _read_scalar(f, typ)
    elem_type = _unpack(f, "I")
    length = _unpack(f, "Q")
    return [_read_scalar(f, elem_type) for _ in range(length)]


def read_gguf_metadata(path: str | Path, max_kv: int | None = None) -> dict[str, Any]:
    path = Path(path)
    with path.open("rb") as f:
        if _read_exact(f, 4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version = _unpack(f, "I")
        tensor_count = _unpack(f, "Q")
        kv_count = _unpack(f, "Q")
        meta: dict[str, Any] = {}
        for _ in range(kv_count if max_kv is None else min(kv_count, max_kv)):
            key = _read_str(f)
            typ = _unpack(f, "I")
            meta[key] = _read_value(f, typ)
    file_type = meta.get("general.file_type")
    quant = FILE_TYPES.get(file_type, str(file_type) if file_type is not None else None)
    arch = meta.get("general.architecture")
    return {
        "path": str(path),
        "size": path.stat().st_size,
        "version": version,
        "tensor_count": tensor_count,
        "metadata_kv_count": kv_count,
        "architecture": arch,
        "arch": arch,
        "n_layers": meta.get(f"{arch}.block_count") if arch else None,
        "ctx_length": meta.get(f"{arch}.context_length") if arch else None,
        "file_type": file_type,
        "quant": quant,
        "n_params": meta.get("general.parameter_count"),
        "metadata": meta,
    }


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_first(path: str | Path, n_bytes: int = 64 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        remaining = n_bytes
        while remaining > 0:
            chunk = f.read(min(1024 * 1024, remaining))
            if not chunk:
                break
            h.update(chunk)
            remaining -= len(chunk)
    return h.hexdigest()


def cached_full_sha256(path: str | Path) -> str | None:
    path = Path(path)
    cache = path.with_suffix(path.suffix + ".sha256")
    if not cache.exists():
        return None
    try:
        text = cache.read_text(encoding="utf-8").strip().split()
        return text[0] if text else None
    except OSError:
        return None


def model_info(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    info: dict[str, Any] = {"path": str(path), "exists": path.exists()}
    if path.exists():
        info["size"] = path.stat().st_size
        info["partial_sha256_64MiB"] = sha256_first(path)
        info["sha256"] = cached_full_sha256(path)
        if path.suffix.lower() == ".gguf":
            try:
                info["gguf"] = read_gguf_metadata(path)
            except Exception as exc:  # noqa: BLE001
                info["gguf_error"] = str(exc)
    return info


def dumps_info(path: str | Path) -> str:
    return json.dumps(model_info(path), indent=2, default=str)
