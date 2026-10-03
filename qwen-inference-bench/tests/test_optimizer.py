from __future__ import annotations

import json
from pathlib import Path
from src.config import load_config
from src.engines.base import EngineConfig
from src.optimizer import Optimizer, StageRunner, format_plan, generate_plan, make_engine_config, parse_stages
from src.results import BenchmarkResult


def test_parse_stage_ranges():
    assert parse_stages("1-3,8,11") == [1, 2, 3, 8, 11]
    assert parse_stages(None) is None


def test_quick_plan_uses_required_gpu_sets_and_baseline_workload():
    cfg = load_config()
    plan = generate_plan(cfg, run_id="unit", quick=True)
    assert plan.quick is True
    assert plan.stage_counts[3] == 3
    baselines = [i for i in plan.items if i.kind == "baseline"]
    assert [b.gpus for b in baselines] == [[3], [2, 3], [0, 1, 2, 3]]
    assert all(b.workload["api_prompt_tokens"] == 8192 for b in baselines)
    assert all(b.workload["api_output_tokens"] == 512 for b in baselines)
    assert "Plan items" in format_plan(plan)


def test_full_plan_has_all_expensive_stages_bounded():
    cfg = load_config()
    plan = generate_plan(cfg, run_id="unit", quick=False)
    assert set(range(1, 12)).issubset(set(plan.stage_counts))
    assert plan.stage_counts[4] >= 40
    assert plan.stage_counts[8] == 3
    assert plan.stage_counts[9] == 2
    assert plan.estimated_minutes < 600
    text = format_plan(plan)
    assert "winner of stage 3" in text
    assert "best mixed-workload config from stage 6" in text


def test_stage_runner_persists_unusable_configs():
    run_dir = Path(".pytest-scratch") / "optimizer-state"
    if run_dir.exists():
        import shutil
        shutil.rmtree(run_dir)
    runner = StageRunner(run_dir)
    cfg = EngineConfig(engine="llama.cpp", gpus=[3])
    runner.start_stage(3)
    runner.record_unusable(cfg.config_id, "OOM during load", stage=3)
    runner.finish_stage(3)

    reloaded = StageRunner(run_dir)
    skip, reason = reloaded.should_skip_expensive(cfg)
    assert skip is True
    assert "OOM" in reason
    assert json.loads((run_dir / "state.json").read_text())["stages"]["3"]["status"] == "done"

    import shutil
    shutil.rmtree(run_dir, ignore_errors=True)


def test_stage_runner_persists_winners():
    run_dir = Path(".pytest-scratch") / "optimizer-winners"
    import shutil
    shutil.rmtree(run_dir, ignore_errors=True)
    runner = StageRunner(run_dir)
    cfg = EngineConfig(engine="llama.cpp", gpus=[2, 3], split_mode="tensor", tensor_split=[1, 1])
    runner.set_winner("stage3_best_multi", cfg, {"score": 123.0})
    loaded = StageRunner(run_dir).get_winner("stage3_best_multi")
    assert loaded is not None
    assert loaded.gpus == [2, 3]
    assert loaded.split_mode == "tensor"
    shutil.rmtree(run_dir, ignore_errors=True)


def test_optimizer_selects_stage3_winners_from_run_results():
    cfg = load_config(overrides={"paths": {"results_dir": ".pytest-scratch/optimizer-select"}})
    import shutil
    shutil.rmtree(cfg.bench.results_dir, ignore_errors=True)
    opt = Optimizer(cfg, run_id="run-select")
    opt.provenance = {"run_id": "run-select"}
    c1 = make_engine_config("llama.cpp", [3])
    c2 = make_engine_config("llama.cpp", [2, 3], split_mode="tensor")
    BenchmarkResult("native_prefill", "llama.cpp", "m", [3], config_id=c1.config_id, config=c1.to_dict(), run_id="run-select", prompt_tokens=4096, prompt_tokens_per_second=700).save(opt.raw_dir)
    BenchmarkResult("native_prefill", "llama.cpp", "m", [2, 3], config_id=c2.config_id, config=c2.to_dict(), run_id="run-select", prompt_tokens=4096, prompt_tokens_per_second=1200).save(opt.raw_dir)
    winners = opt._select_best_from_results()
    assert winners[1].gpus == [3]
    assert winners[2].gpus == [2, 3]
    assert StageRunner(opt.run_dir).get_winner("stage3_best_multi").gpus == [2, 3]
    shutil.rmtree(cfg.bench.results_dir, ignore_errors=True)
