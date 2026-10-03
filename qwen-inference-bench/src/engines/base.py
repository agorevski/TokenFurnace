"""Engine abstraction shared by llama.cpp, vLLM and SGLang backends."""
from __future__ import annotations

import abc
import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class EngineConfig:
    """One concrete, launchable engine configuration.

    `gpus` are physical GPU indices; engines set CUDA_VISIBLE_DEVICES from them.
    """

    engine: str
    gpus: list[int]
    ctx_size: int = 32768
    batch_size: int = 2048  # llama.cpp -b / vLLM max_num_batched_tokens
    ubatch_size: int = 512  # llama.cpp -ub
    flash_attn: bool = True
    split_mode: str = "layer"  # llama.cpp: none | layer | row | tensor ; vLLM: tp | pp | tp+pp
    tensor_split: list[float] | None = None
    parallel: int = 1  # llama.cpp --parallel slots / vLLM max_num_seqs
    kv_unified: bool = False  # llama.cpp --kv-unified: slots share one total KV budget
    cont_batching: bool = True
    prefix_cache: bool = True
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    port: int = 18080
    role: str = "monolithic"  # monolithic | prefill | decode
    draft_model: str | None = None
    extra_args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    @property
    def config_id(self) -> str:
        d = asdict(self)
        d.pop("port", None)
        digest = hashlib.sha1(json.dumps(d, sort_keys=True).encode()).hexdigest()[:8]
        g = "".join(str(x) for x in self.gpus)
        fa = "fa" if self.flash_attn else "nofa"
        return f"{self.engine}-g{g}-{self.split_mode}-b{self.batch_size}-ub{self.ubatch_size}-{fa}-np{self.parallel}-{self.role}-{digest}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["config_id"] = self.config_id
        return d


class EngineUnsupported(RuntimeError):
    """Raised when an engine/config cannot run on this host. Becomes status=unsupported."""


class Engine(abc.ABC):
    name: str = "base"

    @abc.abstractmethod
    def detect(self) -> dict[str, Any]:
        """Return {"available": bool, "version": str|None, "reason": str|None, ...}. Never raises."""

    @abc.abstractmethod
    def server_command(self, cfg: EngineConfig, model_path: str) -> list[str]:
        """Command line to launch an OpenAI-compatible server for cfg. Raise EngineUnsupported if impossible."""

    def server_env(self, cfg: EngineConfig) -> dict[str, str]:
        env = {"CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in cfg.gpus)}
        env.update(cfg.env)
        return env

    def health_path(self) -> str:
        return "/health"

    def supports(self, feature: str) -> tuple[bool, str | None]:
        """feature in {prefix_cache, disaggregated, speculative, native_bench, cont_batching, chunked_prefill}."""
        return False, f"{self.name}: {feature} not implemented"
