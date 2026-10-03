"""vLLM OpenAI-compatible server integration."""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

from .base import Engine, EngineConfig, EngineUnsupported

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TOKENIZER = "/home/algore/models/qwen3.8-27b-awq-int4"


class VllmEngine(Engine):
    name = "vllm"

    def __init__(self, settings: dict[str, Any] | None = None) -> None:
        self.settings = settings or {}
        self.probe_path = Path(self.settings.get("probe_path", PROJECT_ROOT / "results" / "engine_probes" / "vllm.json"))
        self.python_candidates = self._python_candidates()

    def _python_candidates(self) -> list[str]:
        configured = []
        for key in ("python", "python_path", "vllm_python"):
            value = self.settings.get(key)
            if value:
                configured.append(str(value))
        env_dir = self.settings.get("env") or self.settings.get("venv") or self.settings.get("vllm_env")
        if env_dir:
            configured.append(str(Path(env_dir) / "bin" / "python"))
        configured.extend([
            "/home/algore/vllm_env/bin/python",
            "/home/algore/miniconda3/envs/vllm/bin/python",
            "/home/algore/miniconda3/bin/python",
            sys.executable,
        ])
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
            "try:\n import vllm; version=getattr(vllm, '__version__', None)\n"
            "except Exception as e:\n print(json.dumps({'available': False, 'reason': repr(e)})); raise SystemExit(0)\n"
            "print(json.dumps({'available': True, 'version': version, 'python': sys.version.split()[0]}))\n"
        )
        out = subprocess.check_output([python, "-c", code], text=True, timeout=10)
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
                except Exception as exc:  # noqa: BLE001 - detect must not raise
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
            raise EngineUnsupported(str(probe.get("reason") or "vLLM probe did not succeed"))

    def _parallel_sizes(self, cfg: EngineConfig) -> tuple[int, int]:
        n = max(1, len(cfg.gpus))
        mode = cfg.split_mode.lower()
        if mode == "pp":
            return 1, n
        if mode in {"tp+pp", "pp+tp"}:
            pp = 2 if n >= 2 and n % 2 == 0 else 1
            return max(1, n // pp), pp
        return n, 1

    def server_command(self, cfg: EngineConfig, model_path: str) -> list[str]:
        self._ensure_supported()
        tp, pp = self._parallel_sizes(cfg)
        tokenizer = str(self.settings.get("tokenizer") or self.settings.get("tokenizer_path") or DEFAULT_TOKENIZER)
        hf_config = str(self.settings.get("hf_config_path") or tokenizer)
        cmd = [
            self._python(), "-m", "vllm.entrypoints.openai.api_server",
            "--model", model_path,
            "--tokenizer", tokenizer,
            "--hf-config-path", hf_config,
            "--dtype", str(self.settings.get("dtype", "half")),
            "--max-model-len", str(cfg.ctx_size),
            "--max-num-batched-tokens", str(cfg.batch_size),
            "--max-num-seqs", str(cfg.parallel),
            "--tensor-parallel-size", str(tp),
            "--pipeline-parallel-size", str(pp),
            "--gpu-memory-utilization", str(self.settings.get("gpu_memory_utilization", 0.9)),
            "--host", str(self.settings.get("host", "127.0.0.1")),
            "--port", str(cfg.port),
        ]
        if model_path.endswith(".gguf"):
            cmd += ["--load-format", "gguf"]
        cmd.append("--enable-prefix-caching" if cfg.prefix_cache else "--no-enable-prefix-caching")
        if cfg.cont_batching:
            cmd.append("--enable-chunked-prefill")
        cmd.extend(cfg.extra_args)
        return cmd

    def supports(self, feature: str) -> tuple[bool, str | None]:
        if feature == "prefix_cache":
            return True, None
        if feature == "chunked_prefill":
            return True, None
        if feature == "native_bench":
            return False, "vLLM has no llama-bench-style native benchmark"
        if feature == "speculative":
            return True, "vLLM exposes speculative decoding flags; draft model compatibility is model-specific"
        if feature == "disaggregated":
            mods = {
                "P2pNcclConnector": "vllm.distributed.kv_transfer.kv_connector.v1.p2p.p2p_nccl_connector",
                "NixlConnector": "vllm.distributed.kv_transfer.kv_connector.v1.nixl_connector",
                "LMCacheConnectorV1": "vllm.distributed.kv_transfer.kv_connector.v1.lmcache_connector",
            }
            available: list[str] = []
            try:
                code = (
                    "import importlib.util, json\n"
                    f"mods={mods!r}\n"
                    "out=[]\n"
                    "for name, mod in mods.items():\n"
                    "    try:\n"
                    "        ok=importlib.util.find_spec(mod) is not None\n"
                    "    except Exception:\n"
                    "        ok=False\n"
                    "    if ok: out.append(name)\n"
                    "print(json.dumps(out))\n"
                )
                out = subprocess.check_output([self._python(), "-c", code], text=True, timeout=10)
                available = json.loads(out.strip().splitlines()[-1])
            except Exception:
                for name, mod in mods.items():
                    try:
                        if importlib.util.find_spec(mod):
                            available.append(name)
                    except Exception:
                        continue
            if available:
                return True, "available connectors: " + ", ".join(available)
            return False, "no vLLM KV connector modules found"
        return super().supports(feature)
