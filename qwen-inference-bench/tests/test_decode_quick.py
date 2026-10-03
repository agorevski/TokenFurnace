from __future__ import annotations

import asyncio
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

from src.benchmarks import RunContext
from src.benchmarks import decode as decode_mod
from src.config import load_config
from src.engines.base import EngineConfig


def test_decode_quick_uses_configured_8k_512(monkeypatch):
    cfg = load_config(overrides={"paths": {"results_dir": ".pytest-scratch/decode-quick"}})
    calls = {}

    def fake_build_prompt(base_url, n_tokens, seed=0):
        calls["prompt_tokens"] = n_tokens
        return "prompt", n_tokens

    async def fake_run_load(base_url, specs, concurrency, timeout=0):
        calls["max_tokens"] = specs[0].max_tokens
        req = SimpleNamespace(error=None, ttft_ms=10.0, e2e_ms=20.0, itl_ms=[1.0], completion_tokens=specs[0].max_tokens, prompt_tokens=8192, server_timings={})
        return SimpleNamespace(requests=[req], aggregate_output_tokens_per_second=100.0, requests_per_second=1.0)

    monkeypatch.setattr(decode_mod, "build_prompt", fake_build_prompt)
    monkeypatch.setattr(decode_mod, "run_load", fake_run_load)
    monkeypatch.setattr(decode_mod, "measure_with_telemetry", lambda *a, **k: nullcontext(None))
    ctx = RunContext(cfg, cfg.bench.results_dir / "raw", cfg.bench.results_dir / "logs", cfg.bench.results_dir / "telemetry", True, {}, "model", "model")
    res = asyncio.run(decode_mod.run(cfg, EngineConfig(engine="unit", gpus=[2], ctx_size=16384), ctx, "http://unit"))

    assert calls == {"prompt_tokens": 8192, "max_tokens": 512}
    assert res[0].prompt_tokens == 8192
    assert res[0].generation_tokens == 512
