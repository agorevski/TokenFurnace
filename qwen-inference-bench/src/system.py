from __future__ import annotations

import json
import logging
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from src.config import AppConfig, load_config
from src.model import model_info

log = logging.getLogger(__name__)


def _run(cmd: list[str], timeout: int = 20, cwd: str | Path | None = None) -> dict[str, Any]:
    exe = shutil.which(cmd[0]) if not Path(cmd[0]).is_absolute() else (cmd[0] if Path(cmd[0]).exists() else None)
    if exe is None:
        return {"command": cmd, "ok": False, "returncode": None, "stdout": "", "stderr": f"{cmd[0]} not found"}
    try:
        cp = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True, capture_output=True, timeout=timeout, check=False)
        return {"command": cmd, "ok": cp.returncode == 0, "returncode": cp.returncode, "stdout": cp.stdout, "stderr": cp.stderr}
    except Exception as exc:  # noqa: BLE001
        return {"command": cmd, "ok": False, "returncode": None, "stdout": "", "stderr": str(exc)}


def _find(root: Path, name_globs: list[str], maxdepth: int = 4) -> list[str]:
    if not root.exists():
        return []
    matches: list[str] = []
    root_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        current = Path(dirpath)
        depth = len(current.parts) - root_depth
        if depth >= maxdepth:
            dirnames[:] = []
        # Skip obvious heavy or irrelevant trees while keeping discovery under the configured root.
        dirnames[:] = [d for d in dirnames if d not in {".cache", ".conda", ".local", ".npm", ".cargo", ".rustup", "node_modules", ".git"}]
        for filename in filenames:
            p = current / filename
            if any(p.match(g) or filename == g for g in name_globs):
                matches.append(str(p))
                if len(matches) >= 100:
                    return sorted(matches)
    return sorted(matches)


def _detect_python(path: str, module: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"python": path, "available": False, "reason": "missing"}
    code = (
        "import json, sys\n"
        "out={'python': sys.executable, 'python_version': sys.version}\n"
        f"\ntry:\n import {module}\n out['{module}_version']=getattr({module}, '__version__', None)\n"
        "except Exception as e:\n out['error']=repr(e)\n"
        "try:\n import torch\n out['torch_version']=torch.__version__; out['cuda']=torch.version.cuda; out['cuda_available']=torch.cuda.is_available()\n"
        "except Exception as e:\n out['torch_error']=repr(e)\n"
        "print(json.dumps(out))\n"
    )
    res = _run([str(p), "-c", code], timeout=20)
    try:
        data = json.loads(res["stdout"].strip().splitlines()[-1]) if res["stdout"].strip() else {}
    except Exception:
        data = {}
    data.update({"available": res["ok"] and "error" not in data, "returncode": res["returncode"], "stderr": res["stderr"]})
    return data


def _llama_info(cfg: AppConfig) -> dict[str, Any]:
    eng = cfg.engines.get("llama_cpp", {})
    llama_dir = Path(eng.get("llama_dir", cfg.bench.home_root / "llama.cpp-dspark-current"))
    server = Path(eng.get("server_binary", llama_dir / "build-peer2048/bin/llama-server"))
    info: dict[str, Any] = {
        "dir": str(llama_dir),
        "binaries": _find(cfg.bench.home_root, ["llama-server", "llama-cli", "llama-bench"], maxdepth=4),
        "git_commit": _run(["git", "-C", str(llama_dir), "rev-parse", "HEAD"], timeout=10),
        "server_version": _run([str(server), "--version"], timeout=20) if server.exists() else {"ok": False, "stderr": "missing llama-server"},
        "server_mode_exists": server.exists(),
        "cmake_cache": {},
    }
    cache_paths = list(llama_dir.glob("build*/CMakeCache.txt")) + list((llama_dir / "build-peer2048").glob("CMakeCache.txt"))
    for cache in sorted(set(cache_paths))[:3]:
        flags: dict[str, str] = {}
        try:
            for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
                if any(k in line for k in ("CUDA", "CMAKE_CUDA_ARCHITECTURES", "FA", "NCCL", "GGML")) and ":" in line:
                    key, val = line.split("=", 1) if "=" in line else (line, "")
                    flags[key] = val
        except OSError:
            pass
        info["cmake_cache"][str(cache)] = flags
    return info


def collect_system_info() -> dict[str, Any]:
    cfg = load_config()
    root = cfg.bench.home_root
    info: dict[str, Any] = {
        "os": platform.platform(),
        "kernel": platform.release(),
        "python": {"executable": sys.executable, "version": sys.version},
        "commands": {
            "nvidia_smi": _run(["nvidia-smi"], timeout=20),
            "nvidia_smi_L": _run(["nvidia-smi", "-L"], timeout=20),
            "topo_m": _run(["nvidia-smi", "topo", "-m"], timeout=20),
            "topo_p2p_r": _run(["nvidia-smi", "topo", "-p2p", "r"], timeout=20),
            "topo_p2p_w": _run(["nvidia-smi", "topo", "-p2p", "w"], timeout=20),
            "nvlink_status": _run(["nvidia-smi", "nvlink", "--status"], timeout=20),
            "nvcc_version": _run([str(root / "miniconda3/bin/nvcc"), "--version"], timeout=20),
            "lscpu": _run(["lscpu"], timeout=20),
        },
        "llama_cpp": None,
        "models": {"configured": model_info(cfg.model.path), "discovered_qwen_gguf": _find(root / "models", ["*qwen*.gguf", "*Qwen*.gguf"], maxdepth=4)},
        "vllm": [],
        "sglang": None,
        "compatibility_notes": ["Turing sm_75: no native BF16, TF32, FP8, or FP4 tensor cores; use half for vLLM where applicable."],
    }
    info["llama_cpp"] = _llama_info(cfg)
    for py in cfg.engines.get("vllm", {}).get("python_candidates", []):
        info["vllm"].append(_detect_python(py, "vllm"))
    sg_py = cfg.engines.get("sglang", {}).get("python", "venvs/sglang/bin/python")
    if not Path(sg_py).is_absolute():
        sg_py = str(Path.cwd() / sg_py)
    info["sglang"] = _detect_python(sg_py, "sglang")
    return info


def _dataclass_to_dict(obj: Any) -> Any:
    if is_dataclass(obj):
        return asdict(obj)
    return obj


def collect_provenance(cfg: AppConfig) -> dict[str, Any]:
    return {
        "repo": {"commit": _run(["git", "rev-parse", "HEAD"], timeout=10), "status": _run(["git", "status", "--short"], timeout=10)},
        "argv": sys.argv,
        "env": {k: os.environ.get(k) for k in ("CUDA_VISIBLE_DEVICES", "QIB_HOME_ROOT", "PATH")},
        "cuda_driver": _run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"], timeout=20),
        "gpu_power_limits": _run(["nvidia-smi", "--query-gpu=index,power.limit,power.default_limit", "--format=csv,noheader"], timeout=20),
        "topology": _run(["nvidia-smi", "topo", "-m"], timeout=20),
        "model": model_info(cfg.model.path),
        "engines": {"llama_cpp": _llama_info(cfg), "vllm": [_detect_python(p, "vllm") for p in cfg.engines.get("vllm", {}).get("python_candidates", [])]},
        "python": {"executable": sys.executable, "version": sys.version},
        "benchmark_config": json.loads(json.dumps(_dataclass_to_dict(cfg), default=str)),
    }


def gpu_preflight(gpus: list[int]) -> dict[str, Any]:
    query = "index,pid,process_name,used_gpu_memory"
    res = _run(["nvidia-smi", f"--query-compute-apps={query}", "--format=csv,noheader,nounits"], timeout=20)
    foreign = []
    if res["ok"]:
        for line in res["stdout"].splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 4 and parts[0].isdigit() and int(parts[0]) in gpus:
                foreign.append({"gpu": int(parts[0]), "pid": parts[1], "process_name": parts[2], "used_gpu_memory_mib": parts[3]})
    return {"gpus": gpus, "foreign_compute_processes": foreign, "warning": bool(foreign)}


def system_info_text(info: dict[str, Any]) -> str:
    lines = ["Qwen inference benchmark system discovery", ""]
    lines.append(f"OS: {info.get('os')} kernel {info.get('kernel')}")
    lines.append(f"Python: {info.get('python', {}).get('executable')} {info.get('python', {}).get('version', '').split()[0]}")
    model = info.get("models", {}).get("configured", {})
    gguf = model.get("gguf", {}) if isinstance(model, dict) else {}
    lines.append(f"Model: {model.get('path')} exists={model.get('exists')} size={model.get('size')} quant={gguf.get('quant')}")
    llama = info.get("llama_cpp", {}) or {}
    commit = (llama.get("git_commit", {}) or {}).get("stdout", "").strip()
    lines.append(f"llama.cpp: {llama.get('dir')} commit={commit[:12]} server={llama.get('server_mode_exists')}")
    vllm = info.get("vllm", [])
    lines.append("vLLM: " + "; ".join(f"{v.get('python')} available={v.get('available')} version={v.get('vllm_version')} torch={v.get('torch_version')} cuda={v.get('cuda')}" for v in vllm))
    lines.append(f"SGLang: {info.get('sglang')}")
    return "\n".join(lines) + "\n"


def gpu_temperatures() -> dict[int, int]:
    out = _run(["nvidia-smi", "--query-gpu=index,temperature.gpu", "--format=csv,noheader,nounits"], timeout=20).get("stdout", "")
    temps: dict[int, int] = {}
    for line in str(out).splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
            temps[int(parts[0])] = int(parts[1])
    return temps


def thermal_gate(max_temp_c: int | None = None, timeout_s: float | None = None, poll_s: float = 5.0) -> dict[str, Any]:
    """Block until every GPU is at or below max_temp_c (QIB_COOLDOWN_TEMP_C, default 60; 0 disables).

    Sustained 4-GPU load on this host caused a hard power-off, so every engine/bench launch cools down first.
    """
    import time as _time
    limit = int(max_temp_c if max_temp_c is not None else os.environ.get("QIB_COOLDOWN_TEMP_C", "60"))
    timeout = float(timeout_s if timeout_s is not None else os.environ.get("QIB_COOLDOWN_TIMEOUT_S", "900"))
    start = _time.monotonic()
    temps = gpu_temperatures()
    if limit <= 0:
        return {"skipped": True, "temps": temps}
    while temps and max(temps.values()) > limit and _time.monotonic() - start < timeout:
        _time.sleep(poll_s)
        temps = gpu_temperatures()
    return {"limit_c": limit, "waited_s": round(_time.monotonic() - start, 1), "temps": temps, "timed_out": bool(temps and max(temps.values()) > limit)}
