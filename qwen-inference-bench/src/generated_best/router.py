"""Generated router configuration shim."""
from __future__ import annotations

from pathlib import Path
import yaml

from src.router.router import create_app as _create_app

CONFIG_PATH = Path(__file__).with_name("config.yaml")


def load_config() -> dict:
    return yaml.safe_load(CONFIG_PATH.read_text())


def create_app(router_cfg: dict | None = None):
    cfg = {} if router_cfg else dict(load_config().get("router", {}))
    if router_cfg:
        cfg.update(router_cfg)
    if "monolithic_url" not in cfg:
        upstreams = cfg.get("upstreams") or []
        mono = next((u for u in upstreams if u.get("role") == "monolithic"), upstreams[0] if upstreams else None)
        if mono:
            cfg["monolithic_url"] = mono.get("base_url")
    allowed = {"monolithic_url", "monolithic_urls", "slots_per_upstream", "pd_prefill_url", "pd_decode_url", "alternate_url", "thresholds", "slot_save_path"}
    cfg = {k: v for k, v in cfg.items() if k in allowed and v is not None}
    return _create_app(cfg)
