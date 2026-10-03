from __future__ import annotations

import atexit
import logging
import os
import signal
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

log = logging.getLogger(__name__)
_PROCS: set["ManagedProcess"] = set()
_LOCK = threading.Lock()
_HANDLERS = False


def _pid_dir() -> Path:
    return Path.cwd() / "results" / "run" / "pids"


def _register_handlers() -> None:
    global _HANDLERS
    if _HANDLERS:
        return
    _HANDLERS = True
    atexit.register(cleanup_all)
    main_thread = threading.current_thread() is threading.main_thread()
    if not main_thread:
        return
    for sig in (signal.SIGINT, signal.SIGTERM):
        old = signal.getsignal(sig)

        def handler(signum: int, frame: Any, old_handler: Any = old) -> None:
            cleanup_all()
            if callable(old_handler):
                old_handler(signum, frame)
            elif old_handler == signal.SIG_DFL:
                raise SystemExit(128 + signum)

        signal.signal(sig, handler)


@dataclass
class ManagedProcess:
    command: list[str]
    log_dir: Path
    name: str = "process"
    env: dict[str, str] | None = None
    cwd: Path | None = None
    startup_timeout_s: int | None = None

    def __post_init__(self) -> None:
        self.log_dir = Path(self.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.stdout_path = self.log_dir / f"{self.name}.stdout.log"
        self.stderr_path = self.log_dir / f"{self.name}.stderr.log"
        self._stdout_fh: IO[str] | None = None
        self._stderr_fh: IO[str] | None = None
        self.process: subprocess.Popen[str] | None = None
        self.pidfile: Path | None = None
        self._started = False
        _register_handlers()

    @property
    def pid(self) -> int | None:
        return self.process.pid if self.process else None

    @property
    def log_files(self) -> list[str]:
        return [str(self.stdout_path), str(self.stderr_path)]

    def start(self) -> "ManagedProcess":
        if self.process is not None:
            return self
        self._stdout_fh = self.stdout_path.open("a", encoding="utf-8")
        self._stderr_fh = self.stderr_path.open("a", encoding="utf-8")
        env = os.environ.copy()
        if self.env:
            env.update(self.env)
        self.process = subprocess.Popen(
            self.command,
            cwd=str(self.cwd) if self.cwd else None,
            env=env,
            stdout=self._stdout_fh,
            stderr=self._stderr_fh,
            text=True,
            start_new_session=True,
        )
        self._started = True
        pids = _pid_dir()
        pids.mkdir(parents=True, exist_ok=True)
        self.pidfile = pids / f"{self.name}-{self.process.pid}.pid"
        self.pidfile.write_text(f"{self.process.pid}\n", encoding="utf-8")
        with _LOCK:
            _PROCS.add(self)
        if self.startup_timeout_s:
            deadline = time.monotonic() + self.startup_timeout_s
            while time.monotonic() < deadline:
                if self.poll() is not None:
                    raise RuntimeError(f"{self.name} exited during startup with code {self.poll()}")
                time.sleep(0.1)
                break
        return self

    def poll(self) -> int | None:
        return self.process.poll() if self.process else None

    def wait(self, timeout: float | None = None) -> int:
        if not self.process:
            raise RuntimeError("process not started")
        return self.process.wait(timeout=timeout)

    def terminate(self, grace_s: float = 10.0) -> None:
        if not self.process or not self._started:
            return
        if self.process.poll() is None:
            try:
                os.killpg(self.process.pid, signal.SIGTERM)
                self.process.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait(timeout=5)
            except ProcessLookupError:
                pass
        self._cleanup_files()

    def _cleanup_files(self) -> None:
        if self.pidfile:
            try:
                self.pidfile.unlink(missing_ok=True)
            except OSError:
                log.debug("failed removing pidfile %s", self.pidfile, exc_info=True)
        for fh in (self._stdout_fh, self._stderr_fh):
            if fh:
                try:
                    fh.close()
                except OSError:
                    pass
        with _LOCK:
            _PROCS.discard(self)

    def __enter__(self) -> "ManagedProcess":
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.terminate()

    def __hash__(self) -> int:
        return id(self)


def cleanup_all() -> None:
    with _LOCK:
        procs = list(_PROCS)
    for proc in procs:
        try:
            proc.terminate()
        except Exception:  # noqa: BLE001
            log.debug("managed cleanup failed for %s", proc.name, exc_info=True)
