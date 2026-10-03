from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        def repl(m: re.Match[str]) -> str:
            return os.environ.get(m.group(1), m.group(2) or "")
        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


def _deep_update(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v
    return dst


@dataclass
class BenchConfig:
    home_root: Path
    results_dir: Path
    repetitions: int = 5
    long_prompt_repetitions: int = 3
    warmup: int = 1
    prefill_lengths: list[int] = field(default_factory=list)
    decode_lengths: list[int] = field(default_factory=list)
    mixed_workload_classes: dict[str, dict[str, int]] = field(default_factory=dict)
    concurrency_levels: list[int] = field(default_factory=list)
    timeouts: dict[str, int] = field(default_factory=dict)
    quick: dict[str, Any] = field(default_factory=dict)
    prefix: dict[str, Any] = field(default_factory=dict)
    disaggregation: dict[str, Any] = field(default_factory=dict)
    router_thresholds: dict[str, Any] = field(default_factory=dict)
    default_ctx: int = 32768
    max_ctx: int = 131072
    kv_unified_ctx_per_gpu: int = 262144
    mixed_requests_per_slot: int = 2
    mixed_min_requests: int = 6


@dataclass
class ModelSpec:
    name: str
    path: Path
    quant: str | None = None
    size: int | None = None
    family: str | None = None


@dataclass
class HardwareSpec:
    name: str
    gpus: int
    gpu_memory_gb: int | None = None
    compute_capability: str | None = None
    preferred_single_gpu: int | None = None
    preferred_nvlink_pair: list[int] = field(default_factory=list)
    nvlink_pairs: list[list[int]] = field(default_factory=list)


@dataclass
class AppConfig:
    bench: BenchConfig
    model: ModelSpec
    hardware: HardwareSpec
    engines: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_config(config_dir: Path | None = None, overrides: dict | None = None) -> AppConfig:
    config_dir = Path(config_dir) if config_dir else Path(__file__).resolve().parents[1] / "config"
    raw: dict[str, Any] = {}
    for name in ("benchmark.yaml", "models.yaml", "hardware.yaml", "engines.yaml"):
        _deep_update(raw, _read_yaml(config_dir / name))
    if overrides:
        _deep_update(raw, overrides)
    raw = _expand(raw)

    paths = raw.get("paths", {})
    home_root = Path(paths.get("home_root", os.environ.get("QIB_HOME_ROOT", "/home/algore")))
    results_dir = Path(paths.get("results_dir", "results"))
    if not results_dir.is_absolute():
        results_dir = Path(__file__).resolve().parents[1] / results_dir

    b = raw.get("bench", {})
    bench = BenchConfig(
        home_root=home_root,
        results_dir=results_dir,
        repetitions=int(b.get("repetitions", 5)),
        long_prompt_repetitions=int(b.get("long_prompt_repetitions", 3)),
        warmup=int(b.get("warmup", 1)),
        prefill_lengths=list(b.get("prefill_lengths", [])),
        decode_lengths=list(b.get("decode_lengths", [])),
        mixed_workload_classes=dict(b.get("mixed_workload_classes", {})),
        concurrency_levels=list(b.get("concurrency_levels", [])),
        timeouts=dict(b.get("timeouts", {})),
        quick=dict(b.get("quick", {})),
        prefix=dict(b.get("prefix", {})),
        disaggregation=dict(b.get("disaggregation", {})),
        router_thresholds=dict(b.get("router_thresholds", {})),
        default_ctx=int(b.get("default_ctx", 32768)),
        max_ctx=int(b.get("max_ctx", 131072)),
        kv_unified_ctx_per_gpu=int(b.get("kv_unified_ctx_per_gpu", 262144)),
        mixed_requests_per_slot=int(b.get("mixed_requests_per_slot", 2)),
        mixed_min_requests=int(b.get("mixed_min_requests", 6)),
    )
    m = raw.get("model", {})
    model = ModelSpec(
        name=m.get("name", "unknown"),
        path=Path(m.get("path", "")),
        quant=m.get("quant"),
        size=m.get("size"),
        family=m.get("family"),
    )
    h = raw.get("hardware", {})
    hardware = HardwareSpec(
        name=h.get("name", "unknown"),
        gpus=int(h.get("gpus", 0)),
        gpu_memory_gb=h.get("gpu_memory_gb"),
        compute_capability=h.get("compute_capability"),
        preferred_single_gpu=h.get("preferred_single_gpu"),
        preferred_nvlink_pair=list(h.get("preferred_nvlink_pair", [])),
        nvlink_pairs=list(h.get("nvlink_pairs", [])),
    )
    return AppConfig(bench=bench, model=model, hardware=hardware, engines=dict(raw.get("engines", {})), raw=raw)
