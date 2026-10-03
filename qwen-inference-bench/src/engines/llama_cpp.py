"""llama.cpp engine integration and native llama-bench parsing."""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from src.engines.base import Engine, EngineConfig, EngineUnsupported

LOG = logging.getLogger(__name__)


def total_context_for_slots(per_slot_ctx: int, parallel: int) -> int:
    """llama-server ``--ctx-size`` is total KV across slots; return per-slot * slots."""
    return int(per_slot_ctx) * max(1, int(parallel))


def per_slot_context(total_ctx: int, parallel: int) -> int:
    """Return the effective per-slot context for llama-server."""
    return int(total_ctx) // max(1, int(parallel))


def effective_context_budget(total_ctx: int, parallel: int, kv_unified: bool = False) -> int:
    """Return the usable context for one request under llama-server slotting."""
    return int(total_ctx) if kv_unified else per_slot_context(total_ctx, parallel)


@dataclass
class LlamaCppEngine(Engine):
    server_bin: str = "/home/algore/llama.cpp-dspark-current/build-peer2048/bin/llama-server"
    bench_bin: str = "/home/algore/llama.cpp-dspark-current/build-peer2048/bin/llama-bench"
    cli_bin: str = "/home/algore/llama.cpp-dspark-current/build-peer2048/bin/llama-cli"
    llama_dir: str = "/home/algore/llama.cpp-dspark-current"

    name: str = "llama.cpp"

    def _run(self, cmd: list[str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
        return subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, check=False)

    def _help(self) -> str:
        try:
            return self._run([self.server_bin, "--help"], timeout=30).stdout
        except Exception as exc:  # noqa: BLE001
            LOG.debug("failed reading llama-server help: %s", exc)
            return ""

    @staticmethod
    def parse_split_modes(help_text: str) -> list[str]:
        match = re.search(r"--split-mode\s+\{([^}]+)\}", help_text)
        if match:
            return [x.strip() for x in match.group(1).split(",") if x.strip()]
        modes = []
        for mode in ("none", "layer", "row", "tensor"):
            if re.search(rf"\b{mode}\b", help_text):
                modes.append(mode)
        return modes

    @staticmethod
    def parse_cmake_cache(cache_path: Path) -> dict[str, str]:
        keys = ("GGML_CUDA", "CMAKE_CUDA_ARCHITECTURES", "GGML_CUDA_FA", "GGML_CUDA_NCCL", "NCCL")
        out: dict[str, str] = {}
        if not cache_path.exists():
            return out
        for line in cache_path.read_text(errors="replace").splitlines():
            if not line or line.startswith("//") or line.startswith("#") or ":" not in line or "=" not in line:
                continue
            name_type, value = line.split("=", 1)
            name = name_type.split(":", 1)[0]
            if name in keys or any(name.startswith(k) for k in keys):
                out[name] = value
        return out

    def detect(self) -> dict[str, Any]:
        try:
            version = self._run([self.server_bin, "--version"], timeout=10).stdout.strip()
            commit = subprocess.run(
                ["git", "-C", self.llama_dir, "rev-parse", "HEAD"],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                timeout=10,
                check=False,
            ).stdout.strip() or None
            cache = next(Path(self.llama_dir).glob("build*/CMakeCache.txt"), None)
            if Path(self.llama_dir, "build-peer2048", "CMakeCache.txt").exists():
                cache = Path(self.llama_dir, "build-peer2048", "CMakeCache.txt")
            help_text = self._help()
            return {
                "available": True,
                "version": version,
                "git_commit": commit,
                "cmake_flags": self.parse_cmake_cache(cache) if cache else {},
                "split_modes": self.parse_split_modes(help_text),
                "server_bin": self.server_bin,
                "bench_bin": self.bench_bin,
                "cli_bin": self.cli_bin,
            }
        except Exception as exc:  # noqa: BLE001
            return {"available": False, "version": None, "reason": str(exc)}

    @staticmethod
    def _has(help_text: str, flag: str) -> bool:
        return flag in help_text

    @staticmethod
    def _append_if_supported(cmd: list[str], help_text: str, *flags: str) -> None:
        if flags and LlamaCppEngine._has(help_text, flags[0]):
            cmd.extend(flags)

    @staticmethod
    def _extra_value(cfg: EngineConfig, key: str, default: Any = None) -> Any:
        env_key = key.upper().replace("-", "_")
        if env_key in cfg.env:
            return cfg.env[env_key]
        prefix = f"--{key}="
        for i, arg in enumerate(cfg.extra_args):
            if arg == f"--{key}" and i + 1 < len(cfg.extra_args):
                return cfg.extra_args[i + 1]
            if arg.startswith(prefix):
                return arg.split("=", 1)[1]
        return default

    def server_command(self, cfg: EngineConfig, model_path: str) -> list[str]:
        help_text = self._help()
        modes = self.parse_split_modes(help_text)
        if modes and cfg.split_mode not in modes:
            raise EngineUnsupported(f"split mode {cfg.split_mode!r} not supported by llama-server ({modes})")

        cmd = [
            self.server_bin,
            "-m", str(model_path),
            "--host", "127.0.0.1",
            "--port", str(cfg.port),
            "-c", str(cfg.ctx_size),
            "-b", str(cfg.batch_size),
            "-ub", str(cfg.ubatch_size),
            "-ngl", "999",
            "-fa", "on" if cfg.flash_attn else "off",
            "--split-mode", cfg.split_mode,
            "--parallel", str(cfg.parallel),
            "-ctk", cfg.cache_type_k,
            "-ctv", cfg.cache_type_v,
        ]
        if cfg.tensor_split and len(cfg.tensor_split) > 1:
            cmd.extend(["-ts", ",".join(str(x) for x in cfg.tensor_split)])
        cmd.append("-cb" if cfg.cont_batching else "-nocb")
        if cfg.kv_unified:
            if self._has(help_text, "--kv-unified"):
                cmd.append("--kv-unified")
            else:
                raise EngineUnsupported("llama-server does not support --kv-unified")

        if not cfg.prefix_cache:
            if self._has(help_text, "--no-cache-prompt"):
                cmd.append("--no-cache-prompt")
            if self._has(help_text, "--cache-ram"):
                cmd.extend(["--cache-ram", "0"])
        else:
            reuse = self._extra_value(cfg, "cache-reuse")
            if reuse is not None and self._has(help_text, "--cache-reuse"):
                cmd.extend(["--cache-reuse", str(reuse)])

        for flag in ("--metrics", "--slots", "--no-webui"):
            if self._has(help_text, flag):
                cmd.append(flag)

        slot_path = self._extra_value(cfg, "slot-save-path") or cfg.env.get("SLOT_SAVE_PATH")
        if slot_path and self._has(help_text, "--slot-save-path"):
            cmd.extend(["--slot-save-path", str(slot_path)])

        if cfg.draft_model:
            cmd.extend(["-md", cfg.draft_model])
            draft_max = self._extra_value(cfg, "spec-draft-n-max", cfg.env.get("DRAFT_MAX", 8))
            draft_min = self._extra_value(cfg, "spec-draft-n-min", cfg.env.get("DRAFT_MIN", 1))
            if self._has(help_text, "--spec-draft-n-max"):
                cmd.extend(["--spec-draft-n-max", str(draft_max)])
            if self._has(help_text, "--spec-draft-n-min"):
                cmd.extend(["--spec-draft-n-min", str(draft_min)])
            if self._has(help_text, "-ngld"):
                cmd.extend(["-ngld", str(cfg.env.get("DRAFT_NGL", "auto"))])
            if self._has(help_text, "-devd") and cfg.env.get("DRAFT_DEVICE"):
                cmd.extend(["-devd", cfg.env["DRAFT_DEVICE"]])

        cmd.extend(cfg.extra_args)
        return cmd

    def supports(self, feature: str) -> tuple[bool, str | None]:
        if feature == "prefix_cache":
            return True, None
        if feature == "cont_batching":
            return True, None
        if feature == "native_bench":
            return Path(self.bench_bin).exists(), None if Path(self.bench_bin).exists() else "llama-bench not found"
        if feature == "speculative":
            return True, "requires cfg.draft_model and compatible draft checkpoint"
        if feature == "disaggregated":
            return True, "via slot save/restore KV transfer (--slot-save-path)"
        return super().supports(feature)


def _json_from_mixed_output(text: str) -> Any:
    text = text.strip()
    if not text:
        raise ValueError("empty llama-bench output")
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start_candidates = [i for i in (text.find("["), text.find("{")) if i >= 0]
    if not start_candidates:
        raise
    start = min(start_candidates)
    end = max(text.rfind("]"), text.rfind("}"))
    return json.loads(text[start : end + 1])


def parse_llama_bench_json(output: str) -> list[dict[str, Any]]:
    """Parse llama-bench JSON/JSONL output into normalized dictionaries."""
    try:
        data = _json_from_mixed_output(output)
    except Exception:
        rows = []
        for line in output.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            rows.append(json.loads(line))
        data = rows
    if isinstance(data, dict):
        if "results" in data and isinstance(data["results"], list):
            data = data["results"]
        else:
            data = [data]
    out = []
    for row in data:
        if not isinstance(row, dict):
            continue
        norm = dict(row)
        for src, dst in (("avg_ts", "avg_ts"), ("stddev_ts", "stddev_ts"), ("samples_ts", "samples_ts"), ("n_prompt", "n_prompt"), ("n_gen", "n_gen")):
            if src in row:
                norm[dst] = row[src]
        out.append(norm)
    return out


def run_llama_bench(
    cfg: EngineConfig,
    model_path: str,
    n_prompt: list[int],
    n_gen: list[int],
    reps: int,
    log_dir: str | Path,
    timeout: int = 600,
    engine: LlamaCppEngine | None = None,
) -> list[dict[str, Any]]:
    """Run llama-bench with JSON output and return parsed rows."""
    engine = engine or LlamaCppEngine()
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    from src.system import thermal_gate
    (log_dir / "thermal_gate.json").write_text(json.dumps(thermal_gate()), encoding="utf-8")
    cmd = [
        engine.bench_bin,
        "-m", str(model_path),
        "-o", "json",
        "-p", ",".join(str(x) for x in n_prompt),
        "-n", ",".join(str(x) for x in n_gen),
        "-r", str(reps),
        "-sm", cfg.split_mode,
        "-fa", "1" if cfg.flash_attn else "0",
        "-b", str(cfg.batch_size),
        "-ub", str(cfg.ubatch_size),
        "-ngl", "99",
        "-ctk", cfg.cache_type_k,
        "-ctv", cfg.cache_type_v,
    ]
    if cfg.tensor_split and len(cfg.tensor_split) > 1:
        cmd.extend(["-ts", "/".join(str(x) for x in cfg.tensor_split)])
    env = os.environ.copy()
    env.update({"CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in cfg.gpus)})
    env.update(cfg.env)
    proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, env=env, check=False)
    (log_dir / "llama-bench.stdout.json").write_text(proc.stdout)
    (log_dir / "llama-bench.stderr.log").write_text(proc.stderr)
    if proc.returncode != 0:
        raise RuntimeError(f"llama-bench failed with {proc.returncode}: {proc.stderr[-2000:]}")
    rows = parse_llama_bench_json(proc.stdout)
    for row in rows:
        row.setdefault("command", cmd)
        row.setdefault("cuda_visible_devices", env["CUDA_VISIBLE_DEVICES"])
    return rows
