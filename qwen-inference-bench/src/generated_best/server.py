from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import yaml

try:
    import uvicorn
except Exception:  # noqa: BLE001
    uvicorn = None
try:
    from src.runners.process import ManagedProcess
except Exception:  # noqa: BLE001
    ManagedProcess = None

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _cmd_for_process(proc_cfg: dict[str, Any], config_path: Path) -> list[str]:
    cmd = list(proc_cfg.get("command") or [])
    if cmd:
        return [str(x) for x in cmd]
    binary = proc_cfg.get("binary_path")
    model = proc_cfg.get("model_path")
    flags = proc_cfg.get("server_flags") or []
    if not binary:
        raise RuntimeError(f"No binary_path or command for process {proc_cfg.get('name')}")
    return [str(binary), "--model", str(model), "--port", str(proc_cfg.get("port"))] + [str(x) for x in flags]


def _health(url: str, timeout_s: float) -> None:
    deadline = time.time() + timeout_s
    last = None
    with httpx.Client(timeout=2.0) as client:
        while time.time() < deadline:
            try:
                r = client.get(url)
                if r.status_code == 200:
                    return
                last = f"HTTP {r.status_code}"
            except Exception as exc:  # noqa: BLE001
                last = str(exc)
            time.sleep(0.5)
    raise RuntimeError(f"health check failed for {url}: {last}")


def _start_processes(cfg: dict[str, Any], dry_run: bool) -> list[Any]:
    children = []
    for proc_cfg in cfg.get("engine_processes", []):
        cmd = _cmd_for_process(proc_cfg, Path(cfg.get("config_path", "config.yaml")))
        env = os.environ.copy()
        env.update({str(k): str(v) for k, v in (proc_cfg.get("env") or {}).items()})
        gpus = proc_cfg.get("gpus") or cfg.get("gpus") or []
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus)
        print(" ".join(cmd))
        if dry_run:
            continue
        if ManagedProcess is not None:
            child = ManagedProcess(
                command=cmd,
                log_dir=PROJECT_ROOT / "results" / "logs" / "generated_best",
                name=str(proc_cfg.get("name") or "engine"),
                env=env,
                cwd=PROJECT_ROOT,
            ).start()
        else:
            child = subprocess.Popen(cmd, cwd=PROJECT_ROOT, env=env, start_new_session=True)
        children.append(child)
    try:
        for proc_cfg in ([] if dry_run else cfg.get("engine_processes", [])):
            _health(f"http://127.0.0.1:{proc_cfg.get('port')}{proc_cfg.get('health_path', '/health')}", float(proc_cfg.get("startup_timeout_s", 900)))
    except Exception:
        _terminate(children)
        raise
    return children


def _terminate(children: list[Any]) -> None:
    for child in children:
        if hasattr(child, "terminate") and child.__class__.__name__ == "ManagedProcess":
            child.terminate()
            continue
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    deadline = time.time() + 10
    for child in children:
        while child.poll() is None and time.time() < deadline:
            time.sleep(0.1)
        if child.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    ap.add_argument("--profile", default=None, help="profile name from config.yaml (default: default_profile)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args(argv)
    import logging
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    config_path = Path(args.config)
    cfg = yaml.safe_load(config_path.read_text())
    cfg["config_path"] = str(config_path)
    profiles = cfg.get("profiles") or {}
    name = args.profile or cfg.get("default_profile")
    if profiles:
        if name not in profiles:
            raise SystemExit(f"unknown profile {name!r}; available: {', '.join(profiles)}")
        cfg = dict(cfg, engine_processes=profiles[name]["engine_processes"], router=profiles[name]["router"])
        print(f"# profile: {name} - {profiles[name].get('description')}")
    children = _start_processes(cfg, args.dry_run)
    if args.dry_run:
        return 0
    if uvicorn is None:
        _terminate(children)
        raise RuntimeError("uvicorn is required to run the generated router")
    try:
        from src.generated_best.router import create_app
        app = create_app(cfg.get("router", {}))
        uvicorn.run(app, host=args.host, port=args.port or int(cfg.get("router", {}).get("port", 18080)))
    finally:
        _terminate(children)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
