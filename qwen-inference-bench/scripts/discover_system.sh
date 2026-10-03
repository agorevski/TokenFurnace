#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PY="${PYTHON:-$ROOT/.venv/bin/python}"
mkdir -p results/system
run_capture() {
  local name="$1"; shift
  if command -v "$1" >/dev/null 2>&1 || [[ -x "$1" ]]; then
    ("$@" > "results/system/${name}.out" 2> "results/system/${name}.err") || true
  else
    printf '%s not found\n' "$1" > "results/system/${name}.err"
  fi
}
run_capture nvidia-smi nvidia-smi
run_capture nvidia-smi-L nvidia-smi -L
run_capture topo-m nvidia-smi topo -m
run_capture topo-p2p-r nvidia-smi topo -p2p r
run_capture topo-p2p-w nvidia-smi topo -p2p w
run_capture nvlink-status nvidia-smi nvlink --status
run_capture nvcc-version "${QIB_HOME_ROOT:-/home/algore}/miniconda3/bin/nvcc" --version
run_capture lscpu lscpu
"$PY" -m src.cli discover
