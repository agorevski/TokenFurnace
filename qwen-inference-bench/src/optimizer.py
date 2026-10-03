"""Staged benchmark optimizer and dry-run planner."""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import math
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

from src.benchmarks import RunContext
from src.engines import create_engine, engine_registry, normalize_engine_name
from src.engines.base import Engine, EngineConfig, EngineUnsupported
from src.model import read_gguf_metadata
from src.results import BenchmarkResult, STATUS_FAILED, STATUS_SKIPPED, STATUS_SUCCESS, STATUS_UNSUPPORTED, load_results, unsupported
from src.runners.server import ServerHandle, free_port
from src.system import collect_provenance, gpu_preflight
from src.topology import Topology, rank_gpu_subsets

LOG = logging.getLogger(__name__)

STAGE_TITLES = {
    1: "hardware discovery",
    2: "engine discovery",
    3: "baseline GPU/split sweep",
    4: "prefill tuning",
    5: "decode tuning",
    6: "concurrency and replicas",
    7: "KV/prefix cache",
    8: "disaggregation",
    9: "speculative decoding",
    10: "select best per workload",
    11: "generate best package and report",
}


@dataclass(frozen=True)
class PlanItem:
    stage: int
    kind: str
    engine: str
    gpus: list[int] = field(default_factory=list)
    split_mode: str | None = None
    workload: dict[str, Any] = field(default_factory=dict)
    est_minutes: float = 1.0
    cfg: EngineConfig | None = None
    note: str = ""

    @property
    def id(self) -> str:
        parts = [f"s{self.stage}", self.kind, self.engine.replace(".", "_")]
        if self.gpus:
            parts.append("g" + "".join(map(str, self.gpus)))
        if self.split_mode:
            parts.append(self.split_mode)
        if self.workload:
            digest = uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(self.workload, sort_keys=True, default=str)).hex[:8]
            parts.append(digest)
        return "-".join(parts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["id"] = self.id
        d["cfg"] = self.cfg.to_dict() if self.cfg else None
        return d


@dataclass
class BenchmarkPlan:
    run_id: str
    quick: bool
    items: list[PlanItem]

    @property
    def stage_counts(self) -> dict[int, int]:
        out: dict[int, int] = {}
        for item in self.items:
            out[item.stage] = out.get(item.stage, 0) + 1
        return out

    @property
    def estimated_minutes(self) -> float:
        return sum(i.est_minutes for i in self.items)

    def to_dict(self) -> dict[str, Any]:
        return {"run_id": self.run_id, "quick": self.quick, "estimated_minutes": self.estimated_minutes, "stage_counts": self.stage_counts, "items": [i.to_dict() for i in self.items]}


class StageRunner:
    """Persisted stage state for resumable unattended runs."""

    def __init__(self, run_dir: Path):
        self.run_dir = Path(run_dir)
        self.state_path = self.run_dir / "state.json"
        self.state: dict[str, Any] = self._load()

    def _load(self) -> dict[str, Any]:
        if self.state_path.exists():
            try:
                return json.loads(self.state_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                pass
        return {"schema_version": 1, "stages": {}, "unusable_configs": {}}

    def save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path.write_text(json.dumps(self.state, indent=2, default=str), encoding="utf-8")

    def stage_status(self, stage: int) -> str | None:
        return (self.state.get("stages") or {}).get(str(stage), {}).get("status")

    def start_stage(self, stage: int) -> None:
        self.state.setdefault("stages", {})[str(stage)] = {"status": "in_progress", "title": STAGE_TITLES.get(stage), "started_at": time.time()}
        self.save()

    def finish_stage(self, stage: int, status: str = "done", **extra: Any) -> None:
        cur = self.state.setdefault("stages", {}).setdefault(str(stage), {})
        cur.update({"status": status, "completed_at": time.time(), **extra})
        self.save()

    def record_unusable(self, config_id: str, reason: str, stage: int | None = None) -> None:
        self.state.setdefault("unusable_configs", {})[config_id] = {"reason": reason, "stage": stage, "time": time.time()}
        self.save()

    def is_unusable(self, cfg: EngineConfig | str | None) -> bool:
        if cfg is None:
            return False
        config_id = cfg if isinstance(cfg, str) else cfg.config_id
        return config_id in (self.state.get("unusable_configs") or {})

    def should_skip_expensive(self, cfg: EngineConfig | None) -> tuple[bool, str | None]:
        if not self.is_unusable(cfg):
            return False, None
        data = (self.state.get("unusable_configs") or {}).get(cfg.config_id if cfg else "", {})
        return True, data.get("reason") or "config previously marked unusable"

    def set_winner(self, name: str, cfg: EngineConfig, metrics: dict[str, Any] | None = None) -> None:
        self.state.setdefault("winners", {})[name] = {"config": cfg.to_dict(), "metrics": metrics or {}, "time": time.time()}
        self.save()

    def get_winner(self, name: str) -> EngineConfig | None:
        data = (self.state.get("winners") or {}).get(name)
        if not data:
            return None
        cfg = dict(data.get("config") or {})
        cfg.pop("config_id", None)
        allowed = set(EngineConfig.__dataclass_fields__)
        try:
            return EngineConfig(**{k: v for k, v in cfg.items() if k in allowed})
        except Exception:
            return None

    def set_value(self, key: str, value: Any) -> None:
        self.state.setdefault("values", {})[key] = value
        self.save()

    def get_value(self, key: str, default: Any = None) -> Any:
        return (self.state.get("values") or {}).get(key, default)


def new_run_id() -> str:
    return time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]


def _topology_from_config(app_cfg: Any) -> Topology:
    n = int(getattr(app_cfg.hardware, "gpus", 4) or 4)
    links = [["X" if i == j else "SYS" for j in range(n)] for i in range(n)]
    pairs = []
    for pair in getattr(app_cfg.hardware, "nvlink_pairs", []) or []:
        if len(pair) == 2 and max(pair) < n:
            a, b = int(pair[0]), int(pair[1])
            links[a][b] = links[b][a] = "NV2"
            pairs.append((a, b))
    if n >= 4:
        for a in (0, 1):
            for b in (2, 3):
                links[a][b] = links[b][a] = "NODE"
    return Topology(n, links, pairs)


def _tensor_split(gpus: list[int], bias_fast_pair: bool = False) -> list[float] | None:
    if len(gpus) <= 1:
        return None
    if bias_fast_pair and set(gpus) == {0, 1, 2, 3}:
        return [0.8, 0.8, 1.2, 1.2]
    return [1.0] * len(gpus)


def make_engine_config(engine: str, gpus: list[int], *, split_mode: str = "layer", ctx_size: int = 32768, batch_size: int = 2048, ubatch_size: int = 512, flash_attn: bool = True, parallel: int = 1, kv_unified: bool = False, port: int = 18080, role: str = "monolithic", prefix_cache: bool = True, extra_args: list[str] | None = None, env: dict[str, str] | None = None, bias_fast_pair: bool = False) -> EngineConfig:
    return EngineConfig(
        engine=normalize_engine_name(engine),
        gpus=list(gpus),
        ctx_size=ctx_size,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        flash_attn=flash_attn,
        split_mode=split_mode,
        tensor_split=_tensor_split(gpus, bias_fast_pair=bias_fast_pair) if split_mode == "tensor" else None,
        parallel=parallel,
        kv_unified=kv_unified,
        port=port,
        role=role,
        prefix_cache=prefix_cache,
        extra_args=list(extra_args or []),
        env=dict(env or {}),
    )


def _round_ctx(tokens: int) -> int:
    return int(math.ceil(int(tokens) / 256) * 256)


def _model_native_ctx(app_cfg: Any) -> int:
    try:
        return int(read_gguf_metadata(app_cfg.model.path).get("ctx_length") or getattr(app_cfg.bench, "max_ctx", 131072))
    except Exception:
        return int(getattr(app_cfg.bench, "max_ctx", 131072))


def _kv_unified_ctx_budget(gpu_count: int, app_cfg: Any = None) -> int:
    """Total unified KV pool: per-GPU budget x GPU count (validated: 262144/GPU fits Q4_K_M with 32 slots)."""
    per_gpu = int(getattr(getattr(app_cfg, "bench", None), "kv_unified_ctx_per_gpu", 262144) or 262144)
    return per_gpu * max(1, int(gpu_count))


def _baseline_gpu_sets(app_cfg: Any, quick: bool) -> list[list[int]]:
    if quick:
        q = getattr(app_cfg.bench, "quick", {}) or {}
        return [list(x) for x in q.get("gpus", [[3], [2, 3], [0, 1, 2, 3]])]
    topo = _topology_from_config(app_cfg)
    sets = [[3], [2, 3]]
    ranked3 = rank_gpu_subsets(3, topo)
    if ranked3:
        sets.append(ranked3[0])
    sets.append([0, 1, 2, 3])
    return sets


def generate_plan(app_cfg: Any, *, run_id: str | None = None, quick: bool = False, engines: list[str] | None = None, stages: Iterable[int] | None = None, max_minutes: float | None = None) -> BenchmarkPlan:
    run_id = run_id or new_run_id()
    selected_stages = set(stages or (range(1, 12) if not quick else (1, 2, 3, 10, 11)))
    engines = [normalize_engine_name(e) for e in (engines or ["llama.cpp"])]
    items: list[PlanItem] = []

    def add(item: PlanItem) -> None:
        if item.stage not in selected_stages:
            return
        if max_minutes is not None and sum(i.est_minutes for i in items) + item.est_minutes > max_minutes:
            return
        items.append(item)

    if 1 in selected_stages:
        add(PlanItem(1, "discover_hardware", "system", est_minutes=0.1, note="collect system/provenance and GPU topology"))
    if 2 in selected_stages:
        for name in ["llama.cpp", "vllm", "sglang"]:
            add(PlanItem(2, "detect_engine", name, est_minutes=0.2, note="engine.detect() and results/engine_probes JSON"))

    quick_prompt = int((getattr(app_cfg.bench, "quick", {}) or {}).get("prompt_tokens", 8192))
    quick_out = int((getattr(app_cfg.bench, "quick", {}) or {}).get("output_tokens", 512))
    default_ctx = int(getattr(app_cfg.bench, "default_ctx", 32768))
    max_ctx = int(getattr(app_cfg.bench, "max_ctx", 131072))
    baseline_cfgs: list[EngineConfig] = []
    for name in engines:
        if name != "llama.cpp":
            if 3 in selected_stages:
                add(PlanItem(3, "unsupported_baseline", name, est_minutes=0.1, note="optional engine emits unsupported result if not available"))
            continue
        for gpus in _baseline_gpu_sets(app_cfg, quick):
            splits = ["layer"] if len(gpus) == 1 else (["tensor"] if quick else ["layer", "tensor"])
            for split in splits:
                cfg = make_engine_config(name, gpus, split_mode=split, ctx_size=max(default_ctx, quick_prompt + quick_out), batch_size=4096 if quick else 8192, ubatch_size=1024 if quick else 2048, flash_attn=True, parallel=1)
                baseline_cfgs.append(cfg)
                wl = {"native_prefill": [512] if quick else [512, 4096], "native_decode": [128], "api_prompt_tokens": quick_prompt, "api_output_tokens": quick_out, "api_prefill_lengths": [512, quick_prompt], "api_decode_prompt_tokens": quick_prompt, "api_decode_lengths": [quick_out], "repetitions": 3 if quick else getattr(app_cfg.bench, "repetitions", 5)}
                add(PlanItem(3, "baseline", name, gpus, split, wl, 4.0 if quick else 12.0, cfg, "llama-bench plus API prefill 512/8K and API decode 8K/512"))

    if quick:
        add(PlanItem(10, "rank_preliminary", "reporting", est_minutes=0.2, note="aggregate quick measurements and print comparison"))
        add(PlanItem(11, "report_quick", "reporting", est_minutes=0.3, note="write aggregate report"))
        return BenchmarkPlan(run_id, True, items)

    # Full stages use bounded top-config placeholders that StageRunner can prune after earlier failures.
    best_multi = make_engine_config("llama.cpp", [2, 3], split_mode="tensor", ctx_size=max_ctx, batch_size=8192, ubatch_size=2048, parallel=4)
    batches = [2048, 4096, 8192]
    ubatches = [512, 1024, 2048]
    for b in batches:
        for ub in ubatches:
            if ub <= b:
                for fa in (True, False):
                    cfg = make_engine_config("llama.cpp", [2, 3], split_mode="tensor", ctx_size=max_ctx, batch_size=b, ubatch_size=ub, flash_attn=fa, parallel=4)
                    add(PlanItem(4, "prefill_batch_sweep", "llama.cpp", cfg.gpus, cfg.split_mode, {"depends_on": "winner of stage 3 best multi-GPU baseline", "batch_size": b, "ubatch_size": ub, "flash_attn": fa, "native_prefill": [512, 4096]}, 4.0, cfg, "Stage A uses the measured stage-3 multi-GPU winner as its base"))
    topo = _topology_from_config(app_cfg)
    subsets = [[3], [0], [2, 3], [0, 1], [0, 2], [1, 3]] + rank_gpu_subsets(3, topo)[:2] + [[0, 1, 2, 3]]
    seen: set[tuple[int, ...]] = set()
    for subset in subsets:
        key = tuple(subset)
        if key in seen:
            continue
        seen.add(key)
        for split in (["layer"] if len(subset) == 1 else ["layer", "tensor"]):
            cfg = make_engine_config("llama.cpp", subset, split_mode=split, ctx_size=max_ctx, batch_size=8192, ubatch_size=2048, parallel=4)
            add(PlanItem(4, "prefill_topology", "llama.cpp", subset, split, {"batch_size": 8192, "ubatch_size": 2048, "flash_attn": True}, 5.0, cfg, "Stage B"))
    for ub in (1024, 1536, 2048, 3072):
        cfg = make_engine_config("llama.cpp", [0, 1, 2, 3], split_mode="tensor", ctx_size=max_ctx, batch_size=8192, ubatch_size=ub, parallel=4, bias_fast_pair=True)
        add(PlanItem(4, "prefill_finetune", "llama.cpp", cfg.gpus, cfg.split_mode, {"ubatch_size": ub, "tensor_split": cfg.tensor_split}, 4.0, cfg, "Stage C"))
    for n in list(getattr(app_cfg.bench, "prefill_lengths", [])):
        add(PlanItem(4, "prefill_curve", "llama.cpp", best_multi.gpus, best_multi.split_mode, {"depends_on": "top config per GPU count from stage 4B/4C", "prompt_tokens": n, "generation_tokens": 1, "ctx_size": _round_ctx(n + 1024), "parallel": 1, "skip_if_exceeds_native_ctx_or_vram": True}, 3.0 if n <= 8192 else (8.0 if n < 32768 else 15.0), best_multi, "API cold unique prompt curve on measured winners; long prompts use short warmup"))

    for gen in list(getattr(app_cfg.bench, "decode_lengths", [128, 512, 1024, 2048])):
        add(PlanItem(5, "decode_tuning", "llama.cpp", best_multi.gpus, best_multi.split_mode, {"depends_on": "top config per GPU count from stage 4", "prompt_tokens": 512, "generation_tokens": gen}, 3.0, best_multi))

    for cfg in [make_engine_config("llama.cpp", best_multi.gpus, split_mode=best_multi.split_mode, ctx_size=_kv_unified_ctx_budget(len(best_multi.gpus), app_cfg), batch_size=best_multi.batch_size, ubatch_size=best_multi.ubatch_size, parallel=32, kv_unified=True), make_engine_config("llama.cpp", [0, 1, 2, 3], split_mode="tensor", ctx_size=_kv_unified_ctx_budget(4, app_cfg), parallel=32, kv_unified=True), make_engine_config("llama.cpp", [3], ctx_size=_kv_unified_ctx_budget(1, app_cfg), parallel=32, kv_unified=True)]:
        for level in list(getattr(app_cfg.bench, "concurrency_levels", [1, 2, 4, 8, 16, 32])):
            add(PlanItem(6, "concurrency_uniform", "llama.cpp", cfg.gpus, cfg.split_mode, {"depends_on": "top 1/2/4-GPU configs from stage 4", "concurrency": level, "kind": "uniform"}, 5.0, cfg))
            add(PlanItem(6, "concurrency_mixed", "llama.cpp", cfg.gpus, cfg.split_mode, {"depends_on": "top 1/2/4-GPU configs from stage 4", "concurrency": level, "kind": "mixed"}, 5.0, cfg))
    for arch in ("2x2gpu_replicas", "4x1gpu_replicas"):
        for level in list(getattr(app_cfg.bench, "concurrency_levels", [1, 2, 4, 8, 16, 32])):
            add(PlanItem(6, "replica_load", "router", [0, 1, 2, 3], None, {"architecture": arch, "concurrency": level}, 3.0, None, "router round-robin replica load test"))

    for mode in ("off", "on", "persistent_slot_restore"):
        add(PlanItem(7, "prefix_cache", "llama.cpp", best_multi.gpus, best_multi.split_mode, {"depends_on": "best mixed-workload config from stage 6", "mode": mode}, 4.0, best_multi))
    for name in ("A", "B", "C"):
        add(PlanItem(8, "disaggregated", "llama.cpp", [0, 1, 2, 3], None, {"config": name}, 8.0, best_multi))
    for cfg in (make_engine_config("llama.cpp", [3], ctx_size=default_ctx), best_multi):
        add(PlanItem(9, "speculative", "llama.cpp", cfg.gpus, cfg.split_mode, {"target": "best_1gpu" if len(cfg.gpus) == 1 else "best_multi"}, 6.0, cfg))
    add(PlanItem(10, "rank_all", "reporting", est_minutes=0.5, note="ranking.rank_results"))
    add(PlanItem(11, "generate_best_and_report", "reporting", est_minutes=1.0, note="best.generate_best + report"))
    return BenchmarkPlan(run_id, False, items)


def parse_stages(spec: str | None) -> list[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    bad = [x for x in out if x < 1 or x > 11]
    if bad:
        raise ValueError(f"stages out of range: {bad}")
    return sorted(out)


def format_plan(plan: BenchmarkPlan) -> str:
    lines = [f"Run ID: {plan.run_id}", f"Mode: {'quick' if plan.quick else 'full'}", f"Plan items: {len(plan.items)}", f"Estimated duration: {plan.estimated_minutes:.1f} minutes", "", "Stage counts:"]
    for stage in sorted(plan.stage_counts):
        lines.append(f"  {stage:2d} {STAGE_TITLES.get(stage, '')}: {plan.stage_counts[stage]}")
    lines.append("")
    lines.append("| stage | kind | engine | gpus | split | workload | est min |")
    lines.append("|---:|---|---|---|---|---|---:|")
    for item in plan.items:
        wl = json.dumps(item.workload, sort_keys=True)
        if len(wl) > 100:
            wl = wl[:97] + "..."
        lines.append(f"| {item.stage} | {item.kind} | {item.engine} | {item.gpus} | {item.split_mode or ''} | `{wl}` | {item.est_minutes:.1f} |")
    return "\n".join(lines) + "\n"


class Optimizer:
    def __init__(self, app_cfg: Any, *, run_id: str | None = None, quick: bool = False):
        self.app_cfg = app_cfg
        self.run_id = run_id or new_run_id()
        self.results_dir = Path(app_cfg.bench.results_dir)
        self.run_dir = self.results_dir / "runs" / self.run_id
        self.raw_dir = self.results_dir / "raw"
        self.log_dir = self.run_dir / "logs"
        self.telemetry_dir = self.results_dir / "telemetry" / self.run_id
        self.runner = StageRunner(self.run_dir)
        self.provenance: dict[str, Any] = {}
        self.quick = quick
        self._runtime_started_at: float | None = None
        self._runtime_max_minutes: float | None = None

    def prepare_run(self, plan: BenchmarkPlan, command_line: list[str] | None = None) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.provenance = collect_provenance(self.app_cfg)
        self.provenance["run_id"] = self.run_id
        self.provenance["command_line"] = command_line or sys.argv
        manifest = {"run_id": self.run_id, "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "quick": self.quick, "command_line": command_line or sys.argv, "provenance": self.provenance, "plan": plan.to_dict()}
        manifest_path = self.run_dir / "manifest.json"
        if manifest_path.exists():
            # Resumed run: keep the original provenance and record each resume separately.
            n = len(list(self.run_dir.glob("manifest.resume*.json"))) + 1
            manifest_path = self.run_dir / f"manifest.resume{n}.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
        self._log_event("run_prepared", {"run_id": self.run_id, "items": len(plan.items)})

    def _log_event(self, event: str, data: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        with (self.run_dir / "run.log").open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": time.time(), "event": event, **data}, default=str) + "\n")

    def _save_result(self, result: BenchmarkResult) -> None:
        result.run_id = self.run_id
        if not result.provenance:
            result.provenance = self.provenance
        result.save(self.raw_dir)
        if result.status in {STATUS_FAILED, STATUS_UNSUPPORTED} and result.config_id:
            reason = result.reason or result.status
            if "load" in reason.lower() or "oom" in reason.lower() or "out of memory" in reason.lower() or result.status == STATUS_UNSUPPORTED:
                self.runner.record_unusable(result.config_id, reason)

    def _unsupported_for_item(self, item: PlanItem, reason: str) -> BenchmarkResult:
        return unsupported(item.kind, item.engine, self.app_cfg.model.name, item.gpus, reason, config_id=item.cfg.config_id if item.cfg else "", config=item.cfg.to_dict() if item.cfg else {}, provenance=self.provenance)

    def _run_results(self) -> list[BenchmarkResult]:
        return [r for r in load_results(self.raw_dir) if r.run_id == self.run_id]

    @staticmethod
    def _cfg_from_result(result: BenchmarkResult) -> EngineConfig | None:
        data = dict(result.config or {})
        data.pop("config_id", None)
        allowed = set(EngineConfig.__dataclass_fields__)
        try:
            return EngineConfig(**{k: v for k, v in data.items() if k in allowed})
        except Exception:
            return None

    @staticmethod
    def _metric(result: BenchmarkResult, name: str) -> float | None:
        value = getattr(result, name, None)
        if value is None and isinstance(result.stats, dict):
            stat = result.stats.get(name) or result.stats.get("avg_ts")
            if isinstance(stat, dict):
                value = stat.get("mean") or stat.get("p50")
            elif name in {"prompt_tokens_per_second", "decode_tokens_per_second"}:
                value = stat
        try:
            f = float(value)
        except (TypeError, ValueError):
            return None
        return f if math.isfinite(f) else None

    def _select_best_from_results(self) -> dict[int, EngineConfig]:
        scores: dict[str, dict[str, Any]] = {}
        for r in self._run_results():
            if r.status != STATUS_SUCCESS or r.engine != "llama.cpp" or not r.config_id:
                continue
            cfg = self._cfg_from_result(r)
            if cfg is None:
                continue
            s = scores.setdefault(r.config_id, {"cfg": cfg, "score": 0.0, "metrics": {}, "gpu_count": len(cfg.gpus)})
            if r.benchmark in {"native_prefill", "prefill"}:
                val = self._metric(r, "prompt_tokens_per_second")
                if val:
                    weight = 2.0 if (r.prompt_tokens or 0) >= 4096 else 1.0
                    s["score"] += val * weight
                    s["metrics"][f"{r.benchmark}_{r.prompt_tokens}"] = val
            if r.benchmark in {"native_decode", "decode"}:
                val = self._metric(r, "decode_tokens_per_second") or self._metric(r, "aggregate_output_tokens_per_second")
                if val:
                    s["score"] += val * 20.0
                    s["metrics"][f"{r.benchmark}_{r.generation_tokens}"] = val
            if r.benchmark in {"api_baseline"}:
                s["score"] += 1.0
        by_count: dict[int, dict[str, Any]] = {}
        for s in scores.values():
            if s["score"] <= 0:
                continue
            count = int(s["gpu_count"])
            if count not in by_count or s["score"] > by_count[count]["score"]:
                by_count[count] = s
        out: dict[int, EngineConfig] = {}
        for count, s in by_count.items():
            out[count] = s["cfg"]
            self.runner.set_winner(f"stage3_best_{count}gpu", s["cfg"], {"score": s["score"], **s["metrics"]})
        multi = [s for s in by_count.values() if s["gpu_count"] > 1]
        if multi:
            best = max(multi, key=lambda x: x["score"])
            self.runner.set_winner("stage3_best_multi", best["cfg"], {"score": best["score"], **best["metrics"]})
        return out

    def _winner_or_default(self, name: str, default: EngineConfig) -> EngineConfig:
        return self.runner.get_winner(name) or default

    @staticmethod
    def _copy_cfg(cfg: EngineConfig, **kw: Any) -> EngineConfig:
        data = cfg.to_dict()
        data.pop("config_id", None)
        data.update(kw)
        return EngineConfig(**{k: v for k, v in data.items() if k in EngineConfig.__dataclass_fields__})

    @staticmethod
    def _row_prompt(row: dict[str, Any]) -> int:
        return int(row.get("n_prompt") or row.get("pp") or row.get("prompt_tokens") or 0)

    @staticmethod
    def _row_gen(row: dict[str, Any]) -> int:
        return int(row.get("n_gen") or row.get("tg") or row.get("generation_tokens") or 0)

    @staticmethod
    def _row_batch(row: dict[str, Any], default: Any) -> int:
        for key in ("n_batch", "batch_size", "b", "batch"):
            if row.get(key) is not None:
                return int(row[key])
        return int(str(default).split(",", 1)[0])

    @staticmethod
    def _row_ubatch(row: dict[str, Any], default: Any) -> int:
        for key in ("n_ubatch", "ubatch_size", "ub", "ubatch"):
            if row.get(key) is not None:
                return int(row[key])
        return int(str(default).split(",", 1)[0])

    def _save_native_rows(self, cfg: EngineConfig, rows: list[dict[str, Any]], benchmark_prefix: str = "native") -> None:
        for row in rows:
            n_prompt = self._row_prompt(row)
            n_gen = self._row_gen(row)
            bench = f"{benchmark_prefix}_decode" if n_gen else f"{benchmark_prefix}_prefill"
            rate = row.get("avg_ts")
            status = STATUS_SUCCESS if rate is not None else STATUS_FAILED
            reason = None if rate is not None else "llama-bench row did not include avg_ts"
            res = BenchmarkResult(
                benchmark=bench,
                engine=cfg.engine,
                model=self.app_cfg.model.name,
                gpus=cfg.gpus,
                config_id=cfg.config_id,
                config=cfg.to_dict(),
                status=status,
                reason=reason,
                provenance=self.provenance,
                prompt_tokens=n_prompt or None,
                generation_tokens=n_gen or None,
                prompt_tokens_per_second=rate if not n_gen else None,
                decode_tokens_per_second=rate if n_gen else None,
                stats={"avg_ts": row.get("avg_ts"), "stddev_ts": row.get("stddev_ts")},
                samples={"llama_bench": row},
            )
            self._save_result(res)

    def _failure_result(self, benchmark: str, cfg: EngineConfig, exc: Exception, log_dir: Path | None = None) -> BenchmarkResult:
        reason = str(exc)
        logs: list[str] = []
        if log_dir and log_dir.exists():
            for p in sorted(log_dir.glob("*.log"))[-4:]:
                logs.append(str(p))
                try:
                    tail = "\n".join(p.read_text(errors="replace").splitlines()[-20:])
                    if tail:
                        reason = f"{reason}\n--- {p.name} tail ---\n{tail[-2000:]}"
                except OSError:
                    pass
        return BenchmarkResult(benchmark, cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), status=STATUS_FAILED, reason=reason, provenance=self.provenance, log_files=logs)

    def _budget_exceeded(self, max_minutes: float | None, started_at: float) -> bool:
        return bool(max_minutes is not None and (time.monotonic() - started_at) / 60.0 >= max_minutes)

    def _runtime_budget_exceeded(self) -> bool:
        return bool(self._runtime_started_at is not None and self._budget_exceeded(self._runtime_max_minutes, self._runtime_started_at))

    def _run_stage2(self) -> None:
        probes_dir = self.results_dir / "engine_probes"
        probes_dir.mkdir(parents=True, exist_ok=True)
        for name, engine in engine_registry(self.app_cfg).items():
            data = engine.detect()
            (probes_dir / f"{name.replace('.', '_')}.json").write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
            if not data.get("available") and name in {"vllm", "sglang"}:
                self._save_result(unsupported("engine_probe", name, self.app_cfg.model.name, [], data.get("reason") or "engine unavailable", provenance=self.provenance))

    def _run_baseline_item(self, item: PlanItem) -> None:
        if item.cfg is None:
            self._save_result(self._unsupported_for_item(item, "no concrete engine configuration")); return
        skip, reason = self.runner.should_skip_expensive(item.cfg)
        if skip:
            self._save_result(BenchmarkResult(item.kind, item.engine, self.app_cfg.model.name, item.gpus, config_id=item.cfg.config_id, config=item.cfg.to_dict(), status=STATUS_SKIPPED, reason=reason, provenance=self.provenance)); return
        preflight = gpu_preflight(item.gpus)
        self._log_event("gpu_preflight", preflight)
        if preflight.get("warning"):
            LOG.warning("GPU preflight found foreign processes on %s", item.gpus)
        engine = create_engine(item.engine, self.app_cfg)
        detect = engine.detect()
        if not detect.get("available"):
            self._save_result(self._unsupported_for_item(item, detect.get("reason") or "engine unavailable")); return
        if item.engine != "llama.cpp":
            self._save_result(self._unsupported_for_item(item, "non-llama benchmark orchestration is provided by optional engine agents")); return
        self._run_llama_api_item(item, engine)

    def _run_llama_api_item(self, item: PlanItem, engine: Engine) -> None:
        from src.benchmarks import prefill, decode
        from src.engines.llama_cpp import run_llama_bench
        cfg = item.cfg
        assert cfg is not None
        cfg.port = free_port()
        ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / item.id, self.telemetry_dir, self.quick, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
        # Native llama-bench first; failures are recorded but do not hide server/API failures.
        try:
            native_p = item.workload.get("native_prefill") or []
            native_g = item.workload.get("native_decode") or []
            if native_p or native_g:
                rows = []
                if native_p:
                    rows.extend(run_llama_bench(cfg, str(self.app_cfg.model.path), list(native_p), [0], int(item.workload.get("repetitions", 3)), self.log_dir / item.id / "native-prefill"))
                if native_g:
                    rows.extend(run_llama_bench(cfg, str(self.app_cfg.model.path), [0], list(native_g), int(item.workload.get("repetitions", 3)), self.log_dir / item.id / "native-decode"))
                for row in rows:
                    n_prompt = int(row.get("n_prompt") or 0)
                    n_gen = int(row.get("n_gen") or 0)
                    bench = "native_decode" if n_gen else "native_prefill"
                    rate = row.get("avg_ts")
                    status = STATUS_SUCCESS if rate is not None else STATUS_FAILED
                    reason = None if rate is not None else "llama-bench row did not include avg_ts"
                    br = BenchmarkResult(bench, cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), status=status, reason=reason, provenance=self.provenance, prompt_tokens=n_prompt or None, generation_tokens=n_gen or None, repetitions=int(item.workload.get("repetitions", 3)), prompt_tokens_per_second=rate if not n_gen else None, decode_tokens_per_second=rate if n_gen else None, stats={"avg_ts": rate, "stddev_ts": row.get("stddev_ts")}, samples={"llama_bench": row})
                    self._save_result(br)
        except Exception as exc:  # noqa: BLE001
            br = BenchmarkResult("native", cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), status=STATUS_FAILED, reason=str(exc), provenance=self.provenance)
            self._save_result(br)
            self.runner.record_unusable(cfg.config_id, str(exc), stage=item.stage)
            return
        try:
            with ServerHandle(engine, cfg, str(self.app_cfg.model.path), self.log_dir / item.id, startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900))) as server:
                # Quick baseline requires an 8K/512 API decode. Also collect prefill if requested by CLI plan.
                api_prefill_lengths = list(item.workload.get("api_prefill_lengths") or [])
                api_decode_lengths = list(item.workload.get("api_decode_lengths") or [])
                api_decode_prompt = int(item.workload.get("api_decode_prompt_tokens") or (getattr(self.app_cfg.bench, "quick", {}) or {}).get("prompt_tokens", 8192))
                api_reps = int(item.workload.get("repetitions", getattr(self.app_cfg.bench, "repetitions", 5)))
                self._save_result(BenchmarkResult("api_baseline", cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), provenance=self.provenance, workload=item.workload, prompt_tokens=api_decode_prompt, generation_tokens=api_decode_lengths[0] if api_decode_lengths else None, status=STATUS_SUCCESS, reason="server loaded; detailed prefill/decode modules follow", log_files=server.log_files))
                for result in asyncio.run(prefill.run(self.app_cfg, cfg, ctx, server.base_url, lengths=api_prefill_lengths or None, reps=api_reps)):
                    result.log_files.extend(server.log_files)
                    self._save_result(result)
                for result in asyncio.run(decode.run(self.app_cfg, cfg, ctx, server.base_url, lengths=api_decode_lengths or None, prompt_tokens=api_decode_prompt, reps=api_reps)):
                    result.log_files.extend(server.log_files)
                    self._save_result(result)
        except EngineUnsupported as exc:
            self._save_result(self._unsupported_for_item(item, str(exc)))
        except Exception as exc:  # noqa: BLE001
            br = BenchmarkResult(item.kind, cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), status=STATUS_FAILED, reason=str(exc), provenance=self.provenance)
            self._save_result(br)
            if "oom" in str(exc).lower() or "out of memory" in str(exc).lower() or "load" in str(exc).lower():
                self.runner.record_unusable(cfg.config_id, str(exc), stage=item.stage)

    def _run_stage4(self) -> None:
        from src.benchmarks import prefill
        from src.engines.llama_cpp import run_llama_bench

        default_multi = make_engine_config("llama.cpp", [2, 3], split_mode="tensor", ctx_size=int(getattr(self.app_cfg.bench, "max_ctx", 131072)), batch_size=8192, ubatch_size=2048, parallel=1)
        base = self._winner_or_default("stage3_best_multi", default_multi)
        best_a: tuple[float, float, EngineConfig] | None = None
        batches = [2048, 4096, 8192]
        ubatches = [512, 1024, 2048]
        for fa in (True, False):
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 4, "phase": "4A"})
                break
            cfg = self._copy_cfg(base, flash_attn=fa, batch_size=",".join(map(str, batches)), ubatch_size=",".join(map(str, ubatches)))
            log_dir = self.log_dir / "stage4A" / ("fa_on" if fa else "fa_off")
            try:
                rows = run_llama_bench(cfg, str(self.app_cfg.model.path), [512, 4096], [0], int(getattr(self.app_cfg.bench, "repetitions", 5)), log_dir)
                combo_scores: dict[str, tuple[float, float, EngineConfig]] = {}
                for row in rows:
                    b = self._row_batch(row, 8192)
                    ub = self._row_ubatch(row, 2048)
                    if ub > b:
                        continue
                    concrete = self._copy_cfg(base, flash_attn=fa, batch_size=b, ubatch_size=ub)
                    self._save_native_rows(concrete, [row])
                    old4096, old512, _ = combo_scores.get(concrete.config_id, (0.0, 0.0, concrete))
                    score4096 = max(old4096, float(row.get("avg_ts") or 0.0) if self._row_prompt(row) == 4096 else 0.0)
                    score512 = max(old512, float(row.get("avg_ts") or 0.0) if self._row_prompt(row) == 512 else 0.0)
                    combo_scores[concrete.config_id] = (score4096, score512, concrete)
                for candidate in combo_scores.values():
                    if best_a is None or candidate[:2] > best_a[:2]:
                        best_a = candidate
            except Exception as exc:  # noqa: BLE001
                self._save_result(self._failure_result("prefill_batch_sweep", self._copy_cfg(base, flash_attn=fa), exc, log_dir))
        if best_a is None:
            best_a = (0.0, 0.0, base)
        self.runner.set_winner("stage4A_prefill_batch", best_a[2], {"pp4096": best_a[0], "pp512": best_a[1]})

        topo = _topology_from_config(self.app_cfg)
        subsets = [[3], [0], [2, 3], [0, 1], [0, 2], [1, 3]] + rank_gpu_subsets(3, topo)[:2] + [[0, 1, 2, 3]]
        seen: set[tuple[int, ...]] = set()
        winners_by_count: dict[int, tuple[float, EngineConfig]] = {}
        decode_winners_by_count: dict[int, tuple[float, EngineConfig]] = {}
        for subset in subsets:
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 4, "phase": "4B"})
                break
            if tuple(subset) in seen:
                continue
            seen.add(tuple(subset))
            for split in (["layer"] if len(subset) == 1 else ["layer", "tensor"]):
                cfg = self._copy_cfg(best_a[2], gpus=subset, split_mode=split, tensor_split=_tensor_split(subset) if split == "tensor" else None)
                log_dir = self.log_dir / "stage4B" / cfg.config_id
                try:
                    rows = run_llama_bench(cfg, str(self.app_cfg.model.path), [512, 4096], [0, 128], int(getattr(self.app_cfg.bench, "repetitions", 5)), log_dir)
                    self._save_native_rows(cfg, rows)
                    pp4096 = max((float(r.get("avg_ts") or 0.0) for r in rows if self._row_prompt(r) == 4096 and not self._row_gen(r)), default=0.0)
                    tg128 = max((float(r.get("avg_ts") or 0.0) for r in rows if self._row_gen(r) == 128), default=0.0)
                    count = len(subset)
                    if count not in winners_by_count or pp4096 > winners_by_count[count][0]:
                        winners_by_count[count] = (pp4096, cfg)
                    if count not in decode_winners_by_count or tg128 > decode_winners_by_count[count][0]:
                        decode_winners_by_count[count] = (tg128, cfg)
                except Exception as exc:  # noqa: BLE001
                    self._save_result(self._failure_result("prefill_topology", cfg, exc, log_dir))
        for count, (score, cfg) in winners_by_count.items():
            self.runner.set_winner(f"stage4B_best_{count}gpu", cfg, {"pp4096": score})
        for count, (score, cfg) in decode_winners_by_count.items():
            self.runner.set_winner(f"stage4B_best_decode_{count}gpu", cfg, {"tg128": score})
        if winners_by_count:
            best_b = max(winners_by_count.values(), key=lambda x: x[0])[1]
        else:
            best_b = best_a[2]
        self.runner.set_winner("stage4B_best_overall", best_b, {"source": "topology"})

        best_c: tuple[float, EngineConfig] | None = None
        best_c_by_count: dict[int, tuple[float, EngineConfig]] = {}
        ub = int(best_b.ubatch_size) if isinstance(best_b.ubatch_size, int) or str(best_b.ubatch_size).isdigit() else 2048
        for cand_ub in sorted({max(256, ub // 2), ub, ub + max(256, ub // 2), 1536, 3072}):
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 4, "phase": "4C"})
                break
            biases = [None]
            if len(best_b.gpus) == 4 and best_b.split_mode == "tensor":
                biases.append([0.8, 0.8, 1.2, 1.2])
            for bias in biases:
                cfg = self._copy_cfg(best_b, ubatch_size=cand_ub, tensor_split=bias or best_b.tensor_split)
                log_dir = self.log_dir / "stage4C" / cfg.config_id
                try:
                    rows = run_llama_bench(cfg, str(self.app_cfg.model.path), [512, 4096], [0], int(getattr(self.app_cfg.bench, "repetitions", 5)), log_dir)
                    self._save_native_rows(cfg, rows)
                    score = max((float(r.get("avg_ts") or 0.0) for r in rows if self._row_prompt(r) == 4096), default=0.0)
                    if best_c is None or score > best_c[0]:
                        best_c = (score, cfg)
                    count = len(cfg.gpus)
                    prev = winners_by_count.get(count, (0.0, cfg))[0]
                    if score > prev and (count not in best_c_by_count or score > best_c_by_count[count][0]):
                        best_c_by_count[count] = (score, cfg)
                except Exception as exc:  # noqa: BLE001
                    self._save_result(self._failure_result("prefill_finetune", cfg, exc, log_dir))
        tuned = best_c[1] if best_c else best_b
        self.runner.set_winner("stage4C_prefill_tuned", tuned, {"pp4096": best_c[0] if best_c else None})
        for count, (score, cfg) in best_c_by_count.items():
            self.runner.set_winner(f"stage4B_best_{count}gpu", cfg, {"pp4096": score, "source": "stage4C"})
        for count in (1, 2, 3, 4):
            cfg_best = self.runner.get_winner(f"stage4B_best_{count}gpu")
            if cfg_best:
                self.runner.set_winner(f"best_{count}gpu", cfg_best, {"source": "stage4"})

        # API cold prefill curve for top configs by GPU count. Stop increasing lengths for a config after OOM/load failure.
        top_cfgs = {count: self.runner.get_winner(f"best_{count}gpu") for count in (1, 2, 3, 4)}
        top_cfgs = {k: v for k, v in top_cfgs.items() if v is not None}
        lengths = list(getattr(self.app_cfg.bench, "prefill_lengths", []) or [512, 4096, 8192])
        engine = create_engine("llama.cpp", self.app_cfg)
        for count, cfg0 in top_cfgs.items():
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 4, "phase": "prefill_curve"})
                break
            assert cfg0 is not None
            stop = False
            for n in lengths:
                if stop:
                    self._save_result(BenchmarkResult("prefill", cfg0.engine, self.app_cfg.model.name, cfg0.gpus, config_id=cfg0.config_id, config=cfg0.to_dict(), status=STATUS_SKIPPED, reason="skipped after earlier OOM/load failure in increasing prefill curve", provenance=self.provenance, prompt_tokens=n, generation_tokens=1))
                    continue
                native_ctx = _model_native_ctx(self.app_cfg)
                ctx_size = min(_round_ctx(int(n) + 1024), native_ctx)
                reps = int(getattr(self.app_cfg.bench, "long_prompt_repetitions", 3) if int(n) >= 32768 else getattr(self.app_cfg.bench, "repetitions", 5))
                cfg = self._copy_cfg(cfg0, ctx_size=ctx_size, parallel=1, port=free_port())
                if n + 1 > cfg.ctx_size:
                    self._save_result(BenchmarkResult("prefill", cfg.engine, self.app_cfg.model.name, cfg.gpus, config_id=cfg.config_id, config=cfg.to_dict(), status=STATUS_SKIPPED, reason=f"prompt {n} exceeds ctx_size {cfg.ctx_size}", provenance=self.provenance, prompt_tokens=n, generation_tokens=1))
                    continue
                saved_lengths = list(getattr(self.app_cfg.bench, "prefill_lengths", []))
                self.app_cfg.bench.prefill_lengths = [n]
                ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "stage4_curve" / f"{count}gpu_{n}", self.telemetry_dir, False, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
                try:
                    with ServerHandle(engine, cfg, str(self.app_cfg.model.path), ctx.log_dir, startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900))) as server:
                        for r in asyncio.run(prefill.run(self.app_cfg, cfg, ctx, server.base_url, lengths=[int(n)], reps=reps)):
                            r.log_files.extend(server.log_files)
                            self._save_result(r)
                            if r.status == STATUS_FAILED and r.reason and ("oom" in r.reason.lower() or "out of memory" in r.reason.lower()):
                                stop = True
                except Exception as exc:  # noqa: BLE001
                    self._save_result(self._failure_result("prefill", cfg, exc, ctx.log_dir))
                    if "oom" in str(exc).lower() or "out of memory" in str(exc).lower() or "load" in str(exc).lower():
                        stop = True
                finally:
                    self.app_cfg.bench.prefill_lengths = saved_lengths

    def _run_stage5(self) -> None:
        from src.benchmarks import decode
        engine = create_engine("llama.cpp", self.app_cfg)
        for count in (1, 2, 3, 4):
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 5})
                break
            primary = self.runner.get_winner(f"best_{count}gpu") or self.runner.get_winner(f"stage4B_best_{count}gpu") or self.runner.get_winner(f"stage3_best_{count}gpu")
            decode_best = self.runner.get_winner(f"stage4B_best_decode_{count}gpu")
            cfgs = [c for c in (primary, decode_best) if c is not None]
            seen: set[str] = set()
            for cfg0 in cfgs:
                assert cfg0 is not None
                if cfg0.config_id in seen:
                    continue
                seen.add(cfg0.config_id)
                max_gen = max(list(getattr(self.app_cfg.bench, "decode_lengths", [2048])) or [2048])
                ctx_size = _round_ctx(512 + int(max_gen) + 1024)
                cfg = self._copy_cfg(cfg0, ctx_size=ctx_size, parallel=1, port=free_port())
                ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "stage5_decode" / f"{count}gpu" / cfg.config_id, self.telemetry_dir, False, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
                try:
                    with ServerHandle(engine, cfg, str(self.app_cfg.model.path), ctx.log_dir, startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900))) as server:
                        for r in asyncio.run(decode.run(self.app_cfg, cfg, ctx, server.base_url, prompt_tokens=512, reps=int(getattr(self.app_cfg.bench, "repetitions", 5)))):
                            r.log_files.extend(server.log_files)
                            self._save_result(r)
                except Exception as exc:  # noqa: BLE001
                    self._save_result(self._failure_result("decode", cfg, exc, ctx.log_dir))

    def _run_stage6(self) -> None:
        from src.benchmarks import concurrency
        engine = create_engine("llama.cpp", self.app_cfg)
        levels = list(getattr(self.app_cfg.bench, "concurrency_levels", []) or [1, 2, 4, 8, 16, 32])
        max_level = max(levels) if levels else 1
        candidate_counts = (1, 2, 3, 4)
        best_mixed: tuple[float, EngineConfig] | None = None
        for count in candidate_counts:
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 6, "phase": "monolithic"})
                break
            cfg0 = self.runner.get_winner(f"best_{count}gpu") or self.runner.get_winner(f"stage4B_best_{count}gpu") or self.runner.get_winner(f"stage3_best_{count}gpu")
            if cfg0 is None:
                continue
            cfg = self._copy_cfg(cfg0, parallel=max_level, ctx_size=_kv_unified_ctx_budget(count, self.app_cfg), kv_unified=True, port=free_port())
            ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "stage6_concurrency" / f"{count}gpu", self.telemetry_dir, False, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
            try:
                with ServerHandle(engine, cfg, str(self.app_cfg.model.path), ctx.log_dir, startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900))) as server:
                    for r in concurrency.run(self.app_cfg, cfg, ctx, server.base_url):
                        r.log_files.extend(server.log_files)
                        self._save_result(r)
                    for r in concurrency.run_mixed(self.app_cfg, cfg, ctx, server.base_url):
                        r.log_files.extend(server.log_files)
                        self._save_result(r)
                        if r.status == STATUS_SUCCESS and r.aggregate_output_tokens_per_second is not None:
                            score = float(r.aggregate_output_tokens_per_second)
                            if best_mixed is None or score > best_mixed[0]:
                                best_mixed = (score, cfg)
            except Exception as exc:  # noqa: BLE001
                self._save_result(self._failure_result("concurrency", cfg, exc, ctx.log_dir))

        self._run_replicas(engine, max_level)
        if best_mixed:
            self.runner.set_winner("stage6_best_mixed", best_mixed[1], {"aggregate_output_tokens_per_second": best_mixed[0]})

    def _run_replicas(self, engine: Any, max_level: int, *, archs: Iterable[str] | None = None, levels: list[int] | None = None) -> None:
        """Data-parallel replica load test; `levels` restricts concurrency levels (server sizing still uses max_level)."""
        from src.benchmarks import concurrency
        all_archs = {"2x2gpu_replicas": [[0, 1], [2, 3]], "4x1gpu_replicas": [[0], [1], [2], [3]]}
        for arch, gpu_sets in all_archs.items():
            if archs is not None and arch not in archs:
                continue
            if self._runtime_budget_exceeded():
                self._log_event("time_budget_exhausted", {"during_stage": 6, "phase": "replicas"})
                break
            handles: list[ServerHandle] = []
            cfgs = []
            try:
                for i, gpus in enumerate(gpu_sets):
                    split = "tensor" if len(gpus) > 1 else "layer"
                    replica_parallel = max(1, math.ceil(max_level / len(gpu_sets)))
                    tuned = self.runner.get_winner(f"best_{len(gpus)}gpu") or self.runner.get_winner(f"stage4B_best_{len(gpus)}gpu") or self.runner.get_winner(f"stage3_best_{len(gpus)}gpu")
                    if tuned is not None and len(gpus) > 1:
                        split = tuned.split_mode or split
                    cfg = make_engine_config("llama.cpp", gpus, split_mode=split, ctx_size=_kv_unified_ctx_budget(len(gpus), self.app_cfg), batch_size=int(tuned.batch_size) if tuned else 8192, ubatch_size=int(tuned.ubatch_size) if tuned else 2048, flash_attn=bool(tuned.flash_attn) if tuned else True, parallel=replica_parallel, kv_unified=True, port=free_port())
                    cfgs.append(cfg)
                    handle = ServerHandle(engine, cfg, str(self.app_cfg.model.path), self.log_dir / "stage6_replicas" / arch / f"replica{i}", startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900)))
                    handles.append(handle.__enter__())
                # Requests are spread round-robin, so feasibility uses the combined KV pool of all replicas.
                merged = self._copy_cfg(cfgs[0], gpus=[g for s in gpu_sets for g in s], parallel=sum(c.parallel for c in cfgs), ctx_size=sum(int(c.ctx_size) for c in cfgs))
                ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "stage6_replicas" / arch, self.telemetry_dir, False, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
                urls = [h.base_url for h in handles]
                saved_levels = self.app_cfg.bench.concurrency_levels
                if levels is not None:
                    self.app_cfg.bench.concurrency_levels = list(levels)
                try:
                    results = list(concurrency.run(self.app_cfg, merged, ctx, urls))  # type: ignore[arg-type]
                    results += list(concurrency.run_mixed(self.app_cfg, merged, ctx, urls))  # type: ignore[arg-type]
                finally:
                    self.app_cfg.bench.concurrency_levels = saved_levels
                for r in results:
                    r.architecture = arch
                    r.extra["replica_configs"] = [c.to_dict() for c in cfgs]
                    self._save_result(r)
            except Exception as exc:  # noqa: BLE001
                if cfgs:
                    self._save_result(self._failure_result("replica_load", cfgs[0], exc, self.log_dir / "stage6_replicas" / arch))
            finally:
                for h in reversed(handles):
                    h.stop()

    def _run_stage7(self) -> None:
        from src.benchmarks import prefix_cache
        engine = create_engine("llama.cpp", self.app_cfg)
        cfg0 = self.runner.get_winner("stage6_best_mixed") or self.runner.get_winner("stage4B_best_2gpu") or self.runner.get_winner("stage3_best_multi")
        if cfg0 is None:
            self._save_result(unsupported("prefix_cache", "llama.cpp", self.app_cfg.model.name, [], "no measured config winner available for prefix-cache stage", provenance=self.provenance))
            return
        slot_dir = self.run_dir / "slots"
        slot_dir.mkdir(parents=True, exist_ok=True)
        prefix_tokens = int((getattr(self.app_cfg.bench, "prefix", {}) or {}).get("shared_prefix_tokens", 16384))
        ctx_size = max(int(cfg0.ctx_size), _round_ctx(prefix_tokens + int((getattr(self.app_cfg.bench, "prefix", {}) or {}).get("decode_tokens", 128)) + 1024))
        cfg = self._copy_cfg(cfg0, ctx_size=ctx_size, parallel=1 if not getattr(cfg0, "kv_unified", False) else cfg0.parallel, port=free_port(), prefix_cache=True, extra_args=[*cfg0.extra_args, "--slot-save-path", str(slot_dir)])
        ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "stage7_prefix_cache", self.telemetry_dir, False, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
        try:
            with ServerHandle(engine, cfg, str(self.app_cfg.model.path), ctx.log_dir, startup_timeout_s=int(getattr(self.app_cfg.bench, "timeouts", {}).get("startup_s", 900))) as server:
                for r in prefix_cache.run(self.app_cfg, cfg, ctx, server.base_url):
                    r.log_files.extend(server.log_files)
                    self._save_result(r)
                r = prefix_cache.run_persistent_kv(self.app_cfg, cfg, ctx, server.base_url, str(slot_dir))
                r.log_files.extend(server.log_files)
                self._save_result(r)
        except Exception as exc:  # noqa: BLE001
            self._save_result(self._failure_result("prefix_cache", cfg, exc, ctx.log_dir))

    def run_plan(self, plan: BenchmarkPlan, *, dry_run: bool = False, command_line: list[str] | None = None, max_minutes: float | None = None) -> None:
        self.prepare_run(plan, command_line)
        started_at = time.monotonic()
        self._runtime_started_at = started_at
        self._runtime_max_minutes = max_minutes
        if dry_run:
            (self.run_dir / "dry_run_plan.json").write_text(json.dumps(plan.to_dict(), indent=2, default=str), encoding="utf-8")
            self._log_event("dry_run", {"items": len(plan.items), "estimated_minutes": plan.estimated_minutes})
            return
        for stage in sorted(plan.stage_counts):
            if self._budget_exceeded(max_minutes, started_at):
                self._log_event("time_budget_exhausted", {"max_minutes": max_minutes, "before_stage": stage})
                break
            if self.runner.stage_status(stage) == "done":
                self._log_event("stage_skipped_resume", {"stage": stage})
                continue
            self.runner.start_stage(stage)
            try:
                if stage == 1:
                    self._log_event("hardware_discovery", {"model": str(self.app_cfg.model.path), "gpus": getattr(self.app_cfg.hardware, "gpus", None)})
                elif stage == 2:
                    self._run_stage2()
                elif stage == 3:
                    for item in [i for i in plan.items if i.stage == 3]:
                        if self._budget_exceeded(max_minutes, started_at):
                            self._log_event("time_budget_exhausted", {"max_minutes": max_minutes, "during_stage": stage})
                            break
                        self._run_baseline_item(item)
                    self._select_best_from_results()
                elif stage == 4:
                    self._run_stage4()
                elif stage == 5:
                    self._run_stage5()
                elif stage == 6:
                    self._run_stage6()
                elif stage == 7:
                    self._run_stage7()
                elif stage == 8:
                    self._run_disaggregated(plan)
                elif stage == 9:
                    self._run_speculative(plan)
                elif stage in {10, 11}:
                    self._run_reporting(stage)
                self.runner.finish_stage(stage, "done")
            except Exception as exc:  # noqa: BLE001
                self._log_event("stage_failed_continuing", {"stage": stage, "reason": str(exc)})
                self.runner.finish_stage(stage, "failed", reason=str(exc))

    def _run_disaggregated(self, plan: BenchmarkPlan | None = None, names: tuple[str, ...] = ("A", "B", "C")) -> None:
        try:
            from src.benchmarks import disaggregated
            helper = getattr(disaggregated, "run_configs", None)
            ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "disaggregated", self.telemetry_dir, self.quick, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
            engine = create_engine("llama.cpp", self.app_cfg)
            cfg = make_engine_config("llama.cpp", [0, 1, 2, 3], split_mode="tensor")
            if callable(helper):
                for r in helper(self.app_cfg, ctx, engine, str(self.app_cfg.model.path), names=names):
                    self._save_result(r)
            else:
                self._save_result(unsupported("disaggregated", "llama.cpp", self.app_cfg.model.name, [0, 1, 2, 3], "disaggregated.run_configs is not available yet", architecture="disaggregated", config_id=cfg.config_id, config=cfg.to_dict(), provenance=self.provenance))
        except Exception as exc:  # noqa: BLE001
            self._save_result(unsupported("disaggregated", "llama.cpp", self.app_cfg.model.name, [0, 1, 2, 3], str(exc), architecture="disaggregated", provenance=self.provenance))

    def _run_speculative(self, plan: BenchmarkPlan | None = None) -> None:
        try:
            from src.benchmarks import speculative
            helper = getattr(speculative, "run_all", None)
            ctx = RunContext(self.app_cfg, self.raw_dir, self.log_dir / "speculative", self.telemetry_dir, self.quick, self.provenance, str(self.app_cfg.model.path), self.app_cfg.model.name)
            engine = create_engine("llama.cpp", self.app_cfg)
            winners = [self.runner.get_winner("best_1gpu") or self.runner.get_winner("stage4B_best_1gpu") or self.runner.get_winner("stage3_best_1gpu")]
            multi = [self.runner.get_winner(f"best_{c}gpu") or self.runner.get_winner(f"stage4B_best_{c}gpu") for c in (4, 3, 2)]
            winners.append(next((c for c in multi if c is not None), None))
            gpu_sets: list[list[int]] = []
            tuned_by_gpus: dict[tuple[int, ...], EngineConfig] = {}
            for cfg in winners:
                if cfg and cfg.gpus not in gpu_sets:
                    gpu_sets.append(cfg.gpus)
                    tuned_by_gpus[tuple(cfg.gpus)] = cfg
            if not gpu_sets:
                gpu_sets = [[3], [2, 3]]
            if callable(helper):
                for gpus in gpu_sets:
                    for r in helper(self.app_cfg, ctx, engine, str(self.app_cfg.model.path), gpus, tuned=tuned_by_gpus.get(tuple(gpus))):
                        self._save_result(r)
            else:
                for gpus in gpu_sets:
                    cfg = make_engine_config("llama.cpp", gpus, split_mode="tensor" if len(gpus) > 1 else "layer")
                    self._save_result(unsupported("speculative", "llama.cpp", self.app_cfg.model.name, gpus, "speculative.run_all is not available yet", architecture="speculative", config_id=cfg.config_id, config=cfg.to_dict(), provenance=self.provenance))
        except Exception as exc:  # noqa: BLE001
            self._save_result(unsupported("speculative", "llama.cpp", self.app_cfg.model.name, [], str(exc), architecture="speculative", provenance=self.provenance))

    def _run_reporting(self, stage: int) -> None:
        from src.reporting.aggregate import aggregate_results
        from src.reporting.ranking import rank_results
        from src.reporting.report import generate_report
        summary = aggregate_results(self.results_dir)
        rank_results(summary, out_path=self.results_dir / "aggregated" / "ranking.json")
        generate_report(self.results_dir)
        if stage == 11:
            try:
                from src.best import generate_best
                generate_best(self.results_dir, app_cfg=self.app_cfg)
            except RuntimeError as exc:
                self._log_event("generate_best_skipped", {"reason": str(exc)})


def run_benchmark(app_cfg: Any, *, quick: bool = False, engines: list[str] | None = None, stages: list[int] | None = None, dry_run: bool = False, max_minutes: float | None = None, run_id: str | None = None, command_line: list[str] | None = None) -> BenchmarkPlan:
    opt = Optimizer(app_cfg, run_id=run_id, quick=quick)
    plan = generate_plan(app_cfg, run_id=opt.run_id, quick=quick, engines=engines, stages=stages, max_minutes=max_minutes)
    opt.run_plan(plan, dry_run=dry_run, command_line=command_line, max_minutes=max_minutes)
    return plan


__all__ = ["BenchmarkPlan", "Optimizer", "PlanItem", "STAGE_TITLES", "StageRunner", "format_plan", "generate_plan", "make_engine_config", "parse_stages", "run_benchmark"]
