#!/usr/bin/env bash

set -euo pipefail
SCRIPT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=lib/common.sh
source "$SCRIPT_DIR/lib/common.sh"

usage() {
  cat <<'USAGE'
Usage: benchmark-series.sh TARGET [PROFILE] --output-dir PATH

Run against an already healthy server for the selected profile. PATH must not
exist. BASELINE selects an alternate baseline (default: target benchmark.env).
The exact baseline prompt is reused in this order:
  api-decode.json      one request, concurrency 1, baseline API output length
  api-prefill.json     one request, concurrency 1, baseline prefill output length
  api-throughput.json  baseline request count, concurrency, and API output length

Retains comparison-manifest.env, prompt.txt, configuration snapshots, command
and stderr logs, and series-status.txt, including on failure. Native synthetic
token measurements remain a separate benchmark-native.sh invocation.
No server startup, cache reset, or warm-up is performed. Configure the selected
profile's cache state and complete any required warm-up before this series.
USAGE
}

case "${1:-}" in
  -h|--help) usage; exit 0 ;;
  "") usage >&2; exit 1 ;;
esac
target=$1
shift
profile=
if (($#)) && [[ "$1" != -* ]]; then
  profile=$1
  shift
fi
[[ $# == 2 && "$1" == --output-dir && -n "$2" ]] ||
  die "usage: benchmark-series.sh TARGET [PROFILE] --output-dir PATH"
output_dir=$2
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir" || die "output directory must be new: $output_dir"
output_dir=$(cd -- "$output_dir" && pwd)
stage=configuration
record_status() {
  local status=$?
  if ((status)); then
    printf 'failed: %s (exit %s)\n' "$stage" "$status" \
      > "$output_dir/series-status.txt"
    printf 'error: benchmark series failed at %s; evidence: %s\n' \
      "$stage" "$output_dir" >&2
  else
    printf 'complete\n' > "$output_dir/series-status.txt"
  fi
}
trap record_status EXIT

load_target "$target" "$profile"
load_benchmark_baseline
validate_benchmark_profile

"$SCRIPT_DIR/benchmark-config.sh" "$TARGET" "$PROFILE" \
  > "$output_dir/comparison-manifest.env"
cp -- "$BENCHMARK_BASELINE" "$output_dir/benchmark.env"
cp -- "$BENCHMARK_API_PROMPT_FILE" "$output_dir/prompt.txt"
cp -- "$TARGET_DIR/target.env" "$output_dir/target.env"
cp -- "$TARGET_DIR/profiles/$PROFILE.env" "$output_dir/profile.env"
cp -- "$PROJECT_DIR/hardware/$HARDWARE_PROFILE/profile.env" \
  "$output_dir/hardware.env"
sha256sum "$output_dir/benchmark.env" "$output_dir/prompt.txt" \
  > "$output_dir/baseline.sha256"
if command -v git >/dev/null 2>&1 && git -C "$PROJECT_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git -C "$PROJECT_DIR" rev-parse HEAD > "$output_dir/repository-commit.txt"
  git -C "$PROJECT_DIR" status --short > "$output_dir/repository-status.txt"
fi

run_api() {
  stage=$1
  local output_tokens=$2 concurrency=$3 requests=$4 status
  local command=(
    "$SCRIPT_DIR/benchmark-model.sh" "$TARGET" "$PROFILE" --
    --prompt-file "$output_dir/prompt.txt"
    --expected-prompt-tokens "$BENCHMARK_API_PROMPT_TOKENS"
    --temperature "$BENCHMARK_TEMPERATURE"
    --max-tokens "$output_tokens"
    --concurrency "$concurrency" --requests "$requests"
  )
  printf 'Running %s\n' "$stage" >&2
  {
    printf 'BASELINE=%q ' "$output_dir/benchmark.env"
    printf '%q ' "${command[@]}"
    printf '\n'
  } >> "$output_dir/commands.log"
  if BASELINE="$output_dir/benchmark.env" "${command[@]}" \
    > "$output_dir/$stage.json" 2> "$output_dir/$stage.stderr.log"; then
    cat "$output_dir/$stage.stderr.log" >&2
  else
    status=$?
    cat "$output_dir/$stage.stderr.log" >&2
    return "$status"
  fi
}

run_api api-decode "$BENCHMARK_API_OUTPUT_TOKENS" 1 1
run_api api-prefill "$BENCHMARK_API_PREFILL_OUTPUT_TOKENS" 1 1
run_api api-throughput "$BENCHMARK_API_OUTPUT_TOKENS" \
  "$BENCHMARK_API_CONCURRENCY" "$BENCHMARK_API_REQUESTS"
