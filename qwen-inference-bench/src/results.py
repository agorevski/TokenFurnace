"""Shared machine-readable result schema. Every benchmark emits BenchmarkResult."""
from __future__ import annotations

import json
import hashlib
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

STATUS_SUCCESS = "success"
STATUS_FAILED = "failed"
STATUS_UNSUPPORTED = "unsupported"
STATUS_SKIPPED = "skipped"


@dataclass
class BenchmarkResult:
    benchmark: str  # prefill | decode | concurrency | mixed | prefix_cache | disaggregated | speculative | native
    engine: str  # llama.cpp | vllm | sglang
    model: str
    gpus: list[int]
    architecture: str = "monolithic"  # monolithic | disaggregated | speculative
    config_id: str = ""  # stable id for the engine configuration (see EngineConfig.config_id)
    config: dict[str, Any] = field(default_factory=dict)
    status: str = STATUS_SUCCESS
    reason: str | None = None
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    workload: dict[str, Any] = field(default_factory=dict)  # prompt_tokens, generation_tokens, concurrency, ...
    prompt_tokens: int | None = None
    generation_tokens: int | None = None
    concurrency: int | None = None
    repetitions: int | None = None
    ttft_ms: float | None = None
    ttft_p50_ms: float | None = None
    ttft_p95_ms: float | None = None
    ttft_p99_ms: float | None = None
    prompt_tokens_per_second: float | None = None
    decode_tokens_per_second: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    itl_p99_ms: float | None = None
    e2e_latency_p50_ms: float | None = None
    e2e_latency_p95_ms: float | None = None
    e2e_latency_p99_ms: float | None = None
    aggregate_output_tokens_per_second: float | None = None
    aggregate_input_tokens_per_second: float | None = None
    requests_per_second: float | None = None
    gpu_utilization: list[float] | None = None  # mean per GPU (%)
    vram_gb: list[float] | None = None  # peak per GPU (GB)
    power_w: list[float] | None = None  # mean per GPU (W)
    stats: dict[str, Any] = field(default_factory=dict)  # {metric: {mean, median, p50, p95, p99, stdev, min, max, n}}
    samples: dict[str, Any] = field(default_factory=dict)  # raw per-repetition values
    extra: dict[str, Any] = field(default_factory=dict)  # engine-specific (cache hit rate, acceptance rate, ...)
    provenance: dict[str, Any] = field(default_factory=dict)  # see src/system.collect_provenance()
    telemetry_file: str | None = None  # path to raw GPU telemetry samples (jsonl)
    log_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, raw_dir: Path) -> Path:
        raw_dir = Path(raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        key = {
            "architecture": self.architecture,
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "concurrency": self.concurrency,
            "workload": self.workload,
            "status": self.status,
        }
        digest = hashlib.sha1(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:8]
        name = f"{self.benchmark}_{self.engine}_{self.config_id or 'na'}_{self.run_id}_{digest}.json".replace("/", "-")
        path = raw_dir / name
        path.write_text(json.dumps(self.to_dict(), indent=2, default=str))
        return path

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BenchmarkResult":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in known})


def unsupported(benchmark: str, engine: str, model: str, gpus: list[int], reason: str, **kw: Any) -> BenchmarkResult:
    return BenchmarkResult(benchmark=benchmark, engine=engine, model=model, gpus=gpus,
                           status=STATUS_UNSUPPORTED, reason=reason, **kw)


def load_results(raw_dir: Path) -> list[BenchmarkResult]:
    out = []
    for p in sorted(Path(raw_dir).glob("*.json")):
        try:
            out.append(BenchmarkResult.from_dict(json.loads(p.read_text())))
        except Exception:  # noqa: BLE001 - corrupt files are skipped, not fatal
            continue
    return out
