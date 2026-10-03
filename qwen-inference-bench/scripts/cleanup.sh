#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PID_DIR="$ROOT/results/run/pids"
if [[ ! -d "$PID_DIR" ]]; then
  exit 0
fi
for pidfile in "$PID_DIR"/*.pid; do
  [[ -e "$pidfile" ]] || continue
  pid="$(tr -dc '0-9' < "$pidfile")"
  [[ -n "$pid" ]] || { rm -f "$pidfile"; continue; }
  if kill -0 "$pid" 2>/dev/null; then
    kill -TERM "-$pid" 2>/dev/null || kill -TERM "$pid" 2>/dev/null || true
    for _ in {1..20}; do
      kill -0 "$pid" 2>/dev/null || break
      sleep 0.5
    done
    if kill -0 "$pid" 2>/dev/null; then
      kill -KILL "-$pid" 2>/dev/null || kill -KILL "$pid" 2>/dev/null || true
    fi
  fi
  rm -f "$pidfile"
done
