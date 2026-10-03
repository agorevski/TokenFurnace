from pathlib import Path

from src.config import load_config


def test_load_default_config_exposes_engines():
    cfg = load_config()
    assert cfg.bench.repetitions == 5
    assert cfg.bench.quick["repetitions"] == 3
    assert cfg.bench.default_ctx == 32768
    assert cfg.model.quant == "Q4_K_M"
    assert cfg.model.path == Path("/home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf")
    assert "llama_cpp" in cfg.engines
    assert "vllm" in cfg.engines
    assert cfg.bench.router_thresholds["large_prompt_tokens"] == 16384


def test_overrides_and_env_expansion(monkeypatch):
    monkeypatch.setenv("QIB_HOME_ROOT", "/x/home")
    cfg = load_config(overrides={"bench": {"repetitions": 2}, "model": {"path": "${QIB_HOME_ROOT}/m.gguf"}})
    assert cfg.bench.repetitions == 2
    assert cfg.model.path == Path("/x/home/m.gguf")
