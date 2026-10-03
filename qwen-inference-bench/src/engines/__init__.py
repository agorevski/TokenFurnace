"""Engine registry and factory helpers."""
from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from src.engines.base import Engine, EngineConfig, EngineUnsupported
from src.engines.llama_cpp import LlamaCppEngine


class UnavailableEngine(Engine):
    """Placeholder for optional engines whose integration module is absent."""

    def __init__(self, name: str, reason: str):
        self.name = name
        self.reason = reason

    def detect(self) -> dict[str, Any]:
        return {"available": False, "version": None, "reason": self.reason}

    def server_command(self, cfg: EngineConfig, model_path: str) -> list[str]:
        raise EngineUnsupported(self.reason)

    def supports(self, feature: str) -> tuple[bool, str | None]:
        return False, self.reason


@dataclass(frozen=True)
class EngineSpec:
    key: str
    display_name: str
    module: str | None = None
    class_name: str | None = None


ENGINE_SPECS: dict[str, EngineSpec] = {
    "llama.cpp": EngineSpec("llama.cpp", "llama.cpp"),
    "llama_cpp": EngineSpec("llama.cpp", "llama.cpp"),
    "vllm": EngineSpec("vllm", "vllm", "src.engines.vllm", "VllmEngine"),
    "sglang": EngineSpec("sglang", "sglang", "src.engines.sglang", "SGLangEngine"),
}


def normalize_engine_name(name: str) -> str:
    spec = ENGINE_SPECS.get(name) or ENGINE_SPECS.get(name.replace("_", "."))
    return spec.key if spec else name


def _settings(app_cfg: Any, key: str) -> dict[str, Any]:
    engines = getattr(app_cfg, "engines", {}) or {}
    aliases = [key, key.replace(".", "_"), key.replace("_", ".")]
    for alias in aliases:
        val = engines.get(alias)
        if isinstance(val, dict):
            return val
    return {}


def create_engine(name: str, app_cfg: Any | None = None) -> Engine:
    """Instantiate an engine from config, returning an unavailable stub if optional code is absent."""
    spec = ENGINE_SPECS.get(name) or ENGINE_SPECS.get(name.replace("_", "."))
    key = spec.key if spec else name
    settings = _settings(app_cfg, key) if app_cfg is not None else {}
    if key == "llama.cpp":
        return LlamaCppEngine(
            server_bin=str(settings.get("server_binary", LlamaCppEngine.server_bin)),
            bench_bin=str(settings.get("bench_binary", LlamaCppEngine.bench_bin)),
            cli_bin=str(settings.get("cli_binary", LlamaCppEngine.cli_bin)),
            llama_dir=str(settings.get("llama_dir", LlamaCppEngine.llama_dir)),
        )
    if spec and spec.module and spec.class_name:
        try:
            mod = import_module(spec.module)
            cls = getattr(mod, spec.class_name, None)
            if cls is None:
                # Some companion agents may expose a generic Engine class instead.
                cls = getattr(mod, "Engine", None)
            if cls is None:
                return UnavailableEngine(key, f"{spec.module} did not define {spec.class_name}")
            try:
                return cls(settings)  # type: ignore[misc,call-arg]
            except TypeError:
                try:
                    return cls(**settings)  # type: ignore[misc]
                except TypeError:
                    return cls()  # type: ignore[misc]
        except Exception as exc:  # noqa: BLE001
            return UnavailableEngine(key, f"{key} unavailable: {exc}")
    return UnavailableEngine(key, f"unknown engine {name!r}")


def engine_registry(app_cfg: Any | None = None) -> dict[str, Engine]:
    return {"llama.cpp": create_engine("llama.cpp", app_cfg), "vllm": create_engine("vllm", app_cfg), "sglang": create_engine("sglang", app_cfg)}


__all__ = [
    "Engine",
    "EngineConfig",
    "EngineUnsupported",
    "LlamaCppEngine",
    "UnavailableEngine",
    "create_engine",
    "engine_registry",
    "normalize_engine_name",
]
