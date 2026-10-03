#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/algore/miniconda3/envs/vllm/bin/python}"
VENV="$ROOT/venvs/sglang"
"$PYTHON_BIN" -m venv "$VENV"
mkdir -p "$VENV/tmp" "$VENV/pip-cache"
export TMPDIR="$VENV/tmp"
export PIP_CACHE_DIR="$VENV/pip-cache"
"$VENV/bin/python" -m pip install 'sglang[all]==0.5.21'
"$VENV/bin/python" - <<'PY'
import sglang, torch
print(f"sglang={sglang.__version__}")
print(f"torch={torch.__version__}")
PY
