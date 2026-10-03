from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from src.best import generate_best
from src.reporting.aggregate import aggregate_results
from src.results import BenchmarkResult, STATUS_FAILED

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".pytest-scratch" / "best"


def setup_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / "results" / "raw").mkdir(parents=True)


def teardown_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)


def test_generate_best_refuses_without_successes():
    BenchmarkResult(benchmark="decode", engine="llama.cpp", model="m", gpus=[0], config_id="bad", status=STATUS_FAILED, reason="x").save(SCRATCH / "results" / "raw")
    aggregate_results(SCRATCH / "results")
    with pytest.raises(RuntimeError, match="no successful"):
        generate_best(SCRATCH / "results", SCRATCH / "generated")


def test_generate_best_writes_package_from_mixed_winner():
    BenchmarkResult(
        benchmark="mixed", engine="llama.cpp", model="m", gpus=[2, 3], config_id="mix",
        aggregate_output_tokens_per_second=200.0, e2e_latency_p95_ms=1000.0, e2e_latency_p99_ms=1200.0,
        config={"port": 18100, "extra_args": ["--ctx-size", "32768"]}, run_id="mix1",
        provenance={"model": {"partial_sha256_64MiB": "sha"}},
    ).save(SCRATCH / "results" / "raw")
    aggregate_results(SCRATCH / "results")
    cfg = generate_best(SCRATCH / "results", SCRATCH / "generated")
    assert cfg["config_id"] == "mix"
    assert (SCRATCH / "generated" / "config.yaml").exists()
    assert "mix1" in (SCRATCH / "generated" / "README.md").read_text()
    assert (SCRATCH / "generated" / "start.sh").stat().st_mode & 0o111


def test_replica_row_reconstructs_per_replica_configs():
    from src.best import _engine_configs
    row = {"architecture": "4x1gpu_replicas", "engine": "llama.cpp", "gpus": [0, 1, 2, 3],
           "config": {"engine": "llama.cpp", "gpus": [0, 1, 2, 3], "ctx_size": 1048576, "parallel": 32, "split_mode": "layer",
                      "batch_size": 2048, "ubatch_size": 2048, "kv_unified": True}}
    cfgs = _engine_configs(row)
    assert [c.gpus for c in cfgs] == [[0], [1], [2], [3]]
    assert all(c.ctx_size == 262144 and c.parallel == 8 and c.kv_unified for c in cfgs)


def test_mixed_selection_counts_category_wins_at_top_levels():
    from src.best import select_mixed_production
    def row(arch, c, tps, ttft, itl, e2e):
        return {"benchmark": "mixed", "status": "success", "architecture": arch, "config_id": arch, "concurrency": c,
                "aggregate_output_tokens_per_second": tps, "ttft_p95_ms": ttft, "itl_p95_ms": itl, "e2e_latency_p95_ms": e2e}
    rows = [row("a", 16, 32.0, 59.0, 343, 245), row("b", 16, 27.0, 48.0, 226, 171),
            row("a", 32, 23.0, 81.0, 715, 418), row("b", 32, 27.5, 63.0, 485, 292),
            row("a", 1, 99.0, 1.0, 1, 1)]
    chosen, expl = select_mixed_production(rows)
    assert expl["levels"] == [32, 16]
    assert expl["chosen"]["architecture"] == "b"
    assert [r["concurrency"] for r in chosen] == [16, 32]
