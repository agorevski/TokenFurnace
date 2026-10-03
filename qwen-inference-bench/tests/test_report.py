from __future__ import annotations

import shutil
from pathlib import Path

from src.reporting.aggregate import aggregate_results
from src.reporting.report import generate_report
from src.results import BenchmarkResult, STATUS_UNSUPPORTED

ROOT = Path(__file__).resolve().parents[1]
SCRATCH = ROOT / ".pytest-scratch" / "report"


def setup_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)
    (SCRATCH / "raw").mkdir(parents=True)


def teardown_function():
    shutil.rmtree(SCRATCH, ignore_errors=True)


def test_report_writes_markdown_with_missing_system_info_and_status_reason():
    BenchmarkResult(
        benchmark="prefix_cache", engine="llama.cpp", model="m", gpus=[0], config_id="u",
        status=STATUS_UNSUPPORTED, reason="synthetic unsupported", run_id="u1",
    ).save(SCRATCH / "raw")
    BenchmarkResult(
        benchmark="decode", engine="llama.cpp", model="m", gpus=[0], config_id="d",
        decode_tokens_per_second=40.0, itl_p95_ms=30.0, run_id="d1",
    ).save(SCRATCH / "raw")
    aggregate_results(SCRATCH)
    text = generate_report(SCRATCH)
    assert "results/system_info.json was not found" in text
    assert "Decode results" in text and "40.000" in text
    assert "synthetic unsupported" in text
    assert (SCRATCH / "report.md").exists()
