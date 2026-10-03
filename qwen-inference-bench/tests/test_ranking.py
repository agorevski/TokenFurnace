from __future__ import annotations

from src.reporting.ranking import rank_results


def row(config_id, sha="sha", **kw):
    base = {
        "benchmark": "decode", "engine": "llama.cpp", "config_id": config_id, "architecture": "monolithic",
        "gpus": [0], "gpu_count": 1, "model": "m", "status": "success", "sample_count": 3,
        "run_ids": [config_id], "latest_run_id": config_id, "provenance_model_sha": sha,
    }
    base.update(kw)
    return base


def test_ranking_keeps_model_artifacts_separate_and_reports_margin():
    summary = {"rows": [
        row("a", decode_tokens_per_second=50.0, decode_tokens_per_second_stdev=1.0, itl_p95_ms=20.0),
        row("b", decode_tokens_per_second=45.0, decode_tokens_per_second_stdev=1.0, itl_p95_ms=25.0),
        row("c", sha="other", decode_tokens_per_second=100.0, itl_p95_ms=10.0),
    ]}
    ranking = rank_results(summary)
    assert set(ranking["model_groups"]) == {"sha", "other"}
    win = ranking["model_groups"]["sha"]["categories"]["fastest_decode_single_stream"]
    assert win["config_id"] == "a"
    assert win["runner_ups"][0]["config_id"] == "b"
    assert win["statistically_distinguishable"] is True


def test_best_concurrency_uses_slos():
    summary = {"rows": [
        row("c1", benchmark="concurrency", concurrency=4, ttft_p95_ms=9000.0, itl_p95_ms=80.0),
        row("c2", benchmark="concurrency", concurrency=8, ttft_p95_ms=11000.0, itl_p95_ms=80.0),
    ]}
    ranking = rank_results(summary, ttft_slo_ms=10_000, itl_slo_ms=100)
    assert ranking["categories"]["best_concurrency"]["config_id"] == "c1"
