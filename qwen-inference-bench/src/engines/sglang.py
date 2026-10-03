"""SGLang OpenAI-compatible server integration."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .base import Engine, EngineConfig, EngineUnsupported

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = "/home/algore/models/qwen3.8-27b-awq-int4"


class SGLangEngine(Engine):
    name = "sglang"

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or {}
        self.probe_path = Path(self.settings.get("probe_path", PROJECT_ROOT / "results" / "engine_probes" / "sglang.json"))
        self.python_candidates = self._python_candidates()

    def _python_candidates(self) -> list[str]:
        configured = []
        for key in ("python", "python_path", "sglang_python"):
            value = self.settings.get(key)
            if value:
                configured.append(str(value))
        env_dir = self.settings.get("env") or self.settings.get("venv") or PROJECT_ROOT / "venvs" / "sglang"
        configured.append(str(Path(env_dir) / "bin" / "python"))
        configured.append(sys.executable)
        seen: set[str] = set()
        return [p for p in configured if not (p in seen or seen.add(p)) and Path(p).exists()]

    def _probe(self) -> dict[str, Any] | None:
        try:
            return json.loads(self.probe_path.read_text())
        except Exception:
            return None

    def _python_info(self, python: str) -> dict[str, Any]:
        code = (
            "import json, sys\n"
            "try:\n import sglang; version=getattr(sglang, '__version__', None)\n"
            "except Exception as e:\n print(json.dumps({'available': False, 'reason': repr(e)})); raise SystemExit(0)\n"
            "print(json.dumps({'available': True, 'version': version, 'python': sys.version.split()[0]}))\n"
        )
        out = subprocess.check_output([python, "-c", code], text=True, timeout=15)
        return json.loads(out.strip().splitlines()[-1])

    def detect(self) -> dict[str, Any]:
        try:
            probe = self._probe()
            for python in self.python_candidates:
                try:
                    info = self._python_info(python)
                    info["python_path"] = python
                    if probe:
                        info["probe"] = probe
                        info["supported"] = probe.get("status") == "success"
                        if probe.get("status") != "success":
                            info["reason"] = probe.get("reason")
                    return info
                except Exception as exc:  # noqa: BLE001
                    last = repr(exc)
            return {"available": False, "version": None, "reason": locals().get("last", "no python candidates")}
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "version": None, "reason": repr(exc)}

    def _python(self) -> str:
        detected = self.detect()
        if detected.get("available") and detected.get("python_path"):
            return str(detected["python_path"])
        return self.python_candidates[0] if self.python_candidates else sys.executable

    def _ensure_supported(self) -> None:
        probe = self._probe()
        if probe and probe.get("status") != "success":
            raise EngineUnsupported(str(probe.get("reason") or "SGLang probe did not succeed"))

    def server_command(self, cfg: EngineConfig, model_path: str) -> list[str]:
        self._ensure_supported()
        mode = cfg.split_mode.lower()
        if mode == "pp":
            raise EngineUnsupported("SGLang server command does not map EngineConfig split_mode=pp; use tp or dp")
        tp = len(cfg.gpus) if mode in {"tp", "tp+pp", "layer", "tensor"} else int(self.settings.get("tp_size", 1))
        dp = len(cfg.gpus) if mode == "dp" else int(self.settings.get("dp_size", 1))
        tokenizer = str(self.settings.get("tokenizer") or self.settings.get("tokenizer_path") or DEFAULT_TOKENIZER)
        cmd = [
            self._python(), "-m", "sglang.launch_server",
            "--model-path", model_path,
            "--tokenizer-path", tokenizer,
            "--dtype", str(self.settings.get("dtype", "half")),
            "--context-length", str(cfg.ctx_size),
            "--tp-size", str(max(1, tp)),
            "--dp-size", str(max(1, dp)),
            "--host", str(self.settings.get("host", "127.0.0.1")),
            "--port", str(cfg.port),
            "--mem-fraction-static", str(self.settings.get("mem_fraction_static", 0.9)),
            "--max-running-requests", str(cfg.parallel),
            "--chunked-prefill-size", str(cfg.batch_size if cfg.cont_batching else -1),
            "--attention-backend", str(self.settings.get("attention_backend", "torch_native")),
        ]
        if model_path.endswith(".gguf"):
            cmd += ["--load-format", "gguf"]
        if not cfg.prefix_cache:
            cmd.append("--disable-radix-cache")
        if cfg.role in {"prefill", "decode"}:
            cmd += ["--disaggregation-mode", cfg.role]
        cmd.extend(cfg.extra_args)
        return cmd

    def health_path(self) -> str:
        return "/health"

    def supports(self, feature: str) -> tuple[bool, str | None]:
        if feature == "prefix_cache":
            return True, "SGLang RadixAttention prefix cache is enabled unless --disable-radix-cache is used"
        if feature == "chunked_prefill":
            return True, "--chunked-prefill-size controls chunked prefill"
        if feature == "disaggregated":
            return True, "CLI exposes --disaggregation-mode prefill/decode; model/kernel compatibility must be probed"
        if feature == "speculative":
            return True, "SGLang exposes speculative decoding options; draft model compatibility is model-specific"
        if feature == "native_bench":
            return False, "SGLang has no llama-bench-style native benchmark"
        return super().supports(feature)
