from __future__ import annotations

import pytest

from src.cli import build_parser


def test_benchmark_all_dry_run_args_parse():
    parser = build_parser()
    args = parser.parse_args(["benchmark", "--all", "--dry-run", "--stages", "1-3,8", "--gpus", "2,3", "--max-minutes", "15"])
    assert args.command == "benchmark"
    assert args.all is True
    assert args.dry_run is True
    assert args.stages == "1-3,8"
    assert args.gpus == "2,3"
    assert args.max_minutes == 15


def test_subcommands_present_and_engine_choices():
    parser = build_parser()
    assert parser.parse_args(["discover"]).command == "discover"
    assert parser.parse_args(["report"]).command == "report"
    assert parser.parse_args(["best"]).command == "best"
    assert parser.parse_args(["serve", "--", "--dry-run"]).server_args == ["--", "--dry-run"]
    with pytest.raises(SystemExit):
        parser.parse_args(["benchmark", "--engine", "bad"])
