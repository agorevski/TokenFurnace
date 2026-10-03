from __future__ import annotations

import logging
import os
import socket
import time
from pathlib import Path

import httpx

from src.engines.base import Engine, EngineConfig
from src.runners.process import ManagedProcess

log = logging.getLogger(__name__)


def free_port(host: str = "127.0.0.1") -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def _tail(path: Path, lines: int = 50) -> str:
    try:
        data = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(data[-lines:])
    except OSError:
        return ""


class ServerHandle:
    def __init__(self, engine: Engine, cfg: EngineConfig, model_path: str, log_dir: str | Path, startup_timeout_s: int = 900):
        self.engine = engine
        self.cfg = cfg
        self.model_path = model_path
        self.log_dir = Path(log_dir)
        self.startup_timeout_s = startup_timeout_s
        self.proc: ManagedProcess | None = None
        self.base_url = f"http://127.0.0.1:{cfg.port}"
        self.log_files: list[str] = []

    def __enter__(self) -> "ServerHandle":
        from src.system import thermal_gate
        self.thermal_gate = thermal_gate()
        cmd = self.engine.server_command(self.cfg, self.model_path)
        env = os.environ.copy()
        env.update(self.engine.server_env(self.cfg))
        self.proc = ManagedProcess(cmd, self.log_dir, name=f"server-{self.engine.name}-{self.cfg.port}", env=env).start()
        self.log_files = self.proc.log_files
        self._wait_healthy()
        return self

    def _wait_healthy(self) -> None:
        assert self.proc is not None
        url = f"{self.base_url}{self.engine.health_path()}"
        deadline = time.monotonic() + self.startup_timeout_s
        last_error = ""
        while time.monotonic() < deadline:
            code = self.proc.poll()
            if code is not None:
                stderr = _tail(Path(self.proc.stderr_path), 50)
                raise RuntimeError(f"server exited with code {code} before health check {url}\nLast stderr:\n{stderr}")
            try:
                r = httpx.get(url, timeout=5.0)
                if r.status_code == 200:
                    return
                last_error = f"HTTP {r.status_code}: {r.text[:200]}"
            except Exception as exc:  # noqa: BLE001
                last_error = str(exc)
            time.sleep(1.0)
        stderr = _tail(Path(self.proc.stderr_path), 50)
        raise TimeoutError(f"server did not become healthy at {url}: {last_error}\nLast stderr:\n{stderr}")

    def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
            self.proc = None

    def __exit__(self, exc_type, exc, tb) -> None:  # type: ignore[no-untyped-def]
        self.stop()
