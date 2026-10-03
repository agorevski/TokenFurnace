from __future__ import annotations

import json
import shutil
from pathlib import Path

from src.reporting.aggregate import aggregate_results
from src.results import BenchmarkResult, STATUS_FAILED

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".pytest-scratch" / "aggregate"


def setup_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / "raw").mkdir(parents=True)


def teardown_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)


def test_aggregate_combines_repeated_successes_and_status_csv():
    BenchmarkResult(
        benchmark="prefill", engine="llama.cpp", model="m", gpus=[0, 1], config_id="cfg", prompt_tokens=512,
        prompt_tokens_per_second=100.0, timestamp="2026-01-01T00:00:00Z", run_id="r1",
        provenance={"model": {"partial_sha256_64MiB": "sha"}},
    ).save(SCRATCH / "raw")
    BenchmarkResult(
        benchmark="prefill", engine="llama.cpp", model="m", gpus=[0, 1], config_id="cfg", prompt_tokens=512,
        prompt_tokens_per_second=120.0, timestamp="2026-01-02T00:00:00Z", run_id="r2",
        provenance={"model": {"partial_sha256_64MiB": "sha"}},
    ).save(SCRATCH / "raw")
    BenchmarkResult(
        benchmark="decode", engine="llama.cpp", model="m", gpus=[0], config_id="bad", status=STATUS_FAILED,
        reason="synthetic failure", run_id="rf",
    ).save(SCRATCH / "raw")

    summary = aggregate_results(SCRATCH)

    row = next(r for r in summary["rows"] if r["benchmark"] == "prefill")
    assert row["prompt_tokens_per_second"] == 110.0
    assert row["prompt_tokens_per_second_n"] == 2
    assert row["latest_run_id"] == "r2"
    assert row["latest_run_marked"]["r2"] is True
    assert (SCRATCH / "aggregated" / "summary.json").exists()
    assert "synthetic failure" in (SCRATCH / "aggregated" / "status.csv").read_text()


def test_scaling_csv_requires_multiple_gpu_counts_for_same_non_topology_params():
    for gpus, speed, run_id in [([0], 50.0, "g1"), ([0, 1], 90.0, "g2")]:
        BenchmarkResult(
            benchmark="decode", engine="llama.cpp", model="m", gpus=gpus, config_id=f"cfg-{len(gpus)}",
            generation_tokens=128, decode_tokens_per_second=speed, config={"batch_size": 1, "gpus": gpus},
            provenance={"model": {"partial_sha256_64MiB": "sha"}}, run_id=run_id,
        ).save(SCRATCH / "raw")
    aggregate_results(SCRATCH)
    scaling = (SCRATCH / "aggregated" / "scaling.csv").read_text()
    assert "cfg-1" in scaling and "cfg-2" in scaling


def test_single_result_percentile_not_replaced_by_distribution_mean():
    BenchmarkResult(
        benchmark="mixed", engine="llama.cpp", model="m", gpus=[0], config_id="cfg", concurrency=16,
        ttft_p95_ms=188000.0, ttft_ms=48000.0,
        stats={"ttft_ms": {"mean": 48000.0, "p50": 14000.0, "p95": 188000.0, "stdev": 67000.0, "n": 32}},
    ).save(SCRATCH / "raw")
    row = aggregate_results(SCRATCH)["rows"][0]
    assert row["ttft_p95_ms"] == 188000.0
    assert row["ttft_ms"] == 48000.0


def test_modes_are_not_merged():
    for mode, ttft in (("prefix_cache", 1800.0), ("no_prefix_cache", 12400.0)):
        BenchmarkResult(benchmark="prefix_cache", engine="llama.cpp", model="m", gpus=[0], config_id="cfg",
                        ttft_p50_ms=ttft, extra={"mode": mode}).save(SCRATCH / "raw")
    rows = aggregate_results(SCRATCH)["rows"]
    assert sorted(r["ttft_p50_ms"] for r in rows) == [1800.0, 12400.0]
