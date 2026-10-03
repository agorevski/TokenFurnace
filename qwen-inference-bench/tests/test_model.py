import struct
from pathlib import Path

from src.model import read_gguf_metadata, sha256_first


def _kv_string(key: str, value: str) -> bytes:
    return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 8) + struct.pack("<Q", len(value)) + value.encode()


def _kv_u32(key: str, value: int) -> bytes:
    return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 4) + struct.pack("<I", value)


def _kv_u64(key: str, value: int) -> bytes:
    return struct.pack("<Q", len(key)) + key.encode() + struct.pack("<I", 10) + struct.pack("<Q", value)


def test_read_synthetic_tiny_gguf():
    work = Path("tests/.artifacts")
    work.mkdir(exist_ok=True)
    path = work / "tiny.gguf"
    kvs = [
        _kv_string("general.architecture", "qwen35"),
        _kv_u32("general.file_type", 15),
        _kv_u32("qwen35.block_count", 48),
        _kv_u32("qwen35.context_length", 262144),
        _kv_u64("general.parameter_count", 27_000_000_000),
    ]
    path.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, len(kvs)) + b"".join(kvs))
    meta = read_gguf_metadata(path)
    assert meta["version"] == 3
    assert meta["architecture"] == "qwen35"
    assert meta["quant"] == "Q4_K_M"
    assert meta["n_layers"] == 48
    assert meta["ctx_length"] == 262144
    assert meta["n_params"] == 27_000_000_000
    assert len(sha256_first(path, 16)) == 64
    path.unlink(missing_ok=True)
