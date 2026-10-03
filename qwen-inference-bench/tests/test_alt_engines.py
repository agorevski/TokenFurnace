from __future__ import annotations

import pytest

from src.engines.base import EngineConfig, EngineUnsupported
from src.engines.sglang import SGLangEngine
from src.engines.vllm import VllmEngine


def _cfg(**kw):
    data = dict(engine="vllm", gpus=[2, 3], ctx_size=8192, batch_size=1024, parallel=4, port=18123, split_mode="tp", prefix_cache=True)
    data.update(kw)
    return EngineConfig(**data)


def test_vllm_command_construction(monkeypatch):
    engine = VllmEngine({"python": "/opt/vllm/bin/python", "gpu_memory_utilization": 0.88})
    monkeypatch.setattr(engine, "_probe", lambda: {"status": "success"})
    monkeypatch.setattr(engine, "detect", lambda: {"available": True, "python_path": "/opt/vllm/bin/python"})

    cmd = engine.server_command(_cfg(), "/models/qwen.gguf")

    assert cmd[:3] == ["/opt/vllm/bin/python", "-m", "vllm.entrypoints.openai.api_server"]
    assert cmd[cmd.index("--model") + 1] == "/models/qwen.gguf"
    assert cmd[cmd.index("--load-format") + 1] == "gguf"
    assert cmd[cmd.index("--tensor-parallel-size") + 1] == "2"
    assert cmd[cmd.index("--pipeline-parallel-size") + 1] == "1"
    assert cmd[cmd.index("--max-model-len") + 1] == "8192"
    assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "1024"
    assert cmd[cmd.index("--max-num-seqs") + 1] == "4"
    assert "--enable-prefix-caching" in cmd
    assert "--enable-chunked-prefill" in cmd


def test_vllm_unsupported_probe_blocks_server_command():
    engine = VllmEngine()
    with pytest.raises(EngineUnsupported, match="qwen35"):
        engine.server_command(_cfg(), "/models/qwen.gguf")


def test_vllm_detect_never_raises_for_missing_probe():
    engine = VllmEngine({"python": "/path/does/not/exist", "probe_path": "results/engine_probes/does-not-exist.json"})
    result = engine.detect()
    assert "available" in result


def test_sglang_command_construction(monkeypatch):
    engine = SGLangEngine({"python": "/opt/sglang/bin/python", "attention_backend": "triton", "mem_fraction_static": 0.75})
    monkeypatch.setattr(engine, "_probe", lambda: {"status": "success"})
    monkeypatch.setattr(engine, "detect", lambda: {"available": True, "python_path": "/opt/sglang/bin/python"})
    cfg = _cfg(engine="sglang", role="decode", prefix_cache=False)

    cmd = engine.server_command(cfg, "/models/qwen.gguf")

    assert cmd[:3] == ["/opt/sglang/bin/python", "-m", "sglang.launch_server"]
    assert cmd[cmd.index("--model-path") + 1] == "/models/qwen.gguf"
    assert cmd[cmd.index("--load-format") + 1] == "gguf"
    assert cmd[cmd.index("--tp-size") + 1] == "2"
    assert cmd[cmd.index("--context-length") + 1] == "8192"
    assert cmd[cmd.index("--chunked-prefill-size") + 1] == "1024"
    assert cmd[cmd.index("--attention-backend") + 1] == "triton"
    assert ["--disaggregation-mode", "decode"] == cmd[cmd.index("--disaggregation-mode"):cmd.index("--disaggregation-mode") + 2]
    assert "--disable-radix-cache" in cmd


def test_sglang_unsupported_probe_blocks_server_command():
    engine = SGLangEngine()
    with pytest.raises(EngineUnsupported, match="qwen35"):
        engine.server_command(_cfg(engine="sglang"), "/models/qwen.gguf")


def test_sglang_detect_and_health_path_do_not_raise():
    engine = SGLangEngine({"python": "/path/does/not/exist", "probe_path": "results/engine_probes/does-not-exist.json"})
    assert engine.health_path() == "/health"
    assert "available" in engine.detect()
