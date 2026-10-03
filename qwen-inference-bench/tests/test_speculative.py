from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from src.benchmarks.speculative import SpecOption, _attach_correctness, _attach_speedups, _parse_spec_types, scan_draft_models
from src.engines.base import EngineConfig
from src.results import BenchmarkResult


def test_parse_spec_types_from_help_line() -> None:
    help_text = "--spec-type none,draft-simple,draft-mtp,ngram-cache\n  comma-separated list"
    assert _parse_spec_types(help_text) == ["none", "draft-simple", "draft-mtp", "ngram-cache"]


def test_engine_config_accepts_spec_extra_args() -> None:
    cfg = EngineConfig(engine="llama.cpp", gpus=[3], extra_args=["--spec-type", "ngram-cache"], role="ngram-cache")
    d = cfg.to_dict()
    assert d["extra_args"] == ["--spec-type", "ngram-cache"]
    assert "ngram-cache" in d["role"]


def test_scan_draft_models_missing_roots() -> None:
    assert scan_draft_models([Path("does-not-exist-for-spec-test")], target_arch="qwen35", target_vocab=1) == []


def test_speedup_and_correctness_attachment() -> None:
    base = BenchmarkResult("speculative", "llama.cpp", "m", [3], generation_tokens=256, decode_tokens_per_second=10.0, workload={"prompt_label": "p"}, extra={"mode": "baseline"}, samples={"requests": [{"text": "abc"}]})
    spec = BenchmarkResult("speculative", "llama.cpp", "m", [3], generation_tokens=256, decode_tokens_per_second=15.0, workload={"prompt_label": "p"}, extra={"mode": "ngram-cache"}, samples={"requests": [{"text": "abc"}]})
    results = [base, spec]
    _attach_speedups(results)
    _attach_correctness(results)
    assert spec.extra["speedup_vs_baseline"] == 1.5
    assert spec.extra["correctness"]["greedy_identical_to_baseline"] is True


def test_spec_option_serializable() -> None:
    opt = SpecOption("ngram-cache", "ngram", ["--spec-type", "ngram-cache"], metadata={"x": 1})
    assert opt.to_dict()["flags"] == ["--spec-type", "ngram-cache"]
