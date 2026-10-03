# Generated best Qwen3 serving configuration

Generated 2026-10-02T17:31:59-0700 from measured results only (run ids: 20261002T040100Z-6bf30696).
Model SHA-256: `b44bc46a6be89a859576ccc8a72024d80cbbdeb6c8838686d7a25054d4a4f75f`.

## Start

```bash
./src/generated_best/start.sh --dry-run            # print engine commands
./src/generated_best/start.sh                      # default profile (mixed_production)
./src/generated_best/start.sh --profile interactive
```

The server launches each llama-server process pinned with `CUDA_VISIBLE_DEVICES`, waits for `/health`,
then serves an OpenAI-compatible router on port 18080: `/v1/completions`, `/v1/chat/completions`
(streaming supported), `/v1/models`, `/health`, `/metrics`. Requests are balanced across replicas by
least in-flight requests, with prefix-hash affinity for long prompts so llama.cpp prompt caching stays effective.

## Profiles

### `mixed_production` (default)

Measured mixed-workload winner: 4x1gpu_replicas on GPUs [0, 1, 2, 3]

- `mixed-0` GPUs [0] port 18081: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18081 -c 262144 -b 2048 -ub 2048 -ngl 999 -fa on --split-mode layer --parallel 8 -ctk f16 -ctv f16 -cb --kv-unified --metrics --slots --no-webui`
- `mixed-1` GPUs [1] port 18082: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18082 -c 262144 -b 2048 -ub 2048 -ngl 999 -fa on --split-mode layer --parallel 8 -ctk f16 -ctv f16 -cb --kv-unified --metrics --slots --no-webui`
- `mixed-2` GPUs [2] port 18083: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18083 -c 262144 -b 2048 -ub 2048 -ngl 999 -fa on --split-mode layer --parallel 8 -ctk f16 -ctv f16 -cb --kv-unified --metrics --slots --no-webui`
- `mixed-3` GPUs [3] port 18084: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18084 -c 262144 -b 2048 -ub 2048 -ngl 999 -fa on --split-mode layer --parallel 8 -ctk f16 -ctv f16 -cb --kv-unified --metrics --slots --no-webui`

| Concurrency | Agg output tok/s | p95 TTFT | p95 ITL | p95 e2e |
|---:|---:|---:|---:|---:|
| 1 | 12.1 | 53.5 s | 46 ms | 93.6 s |
| 2 | 19.1 | 50.1 s | 44 ms | 88.9 s |
| 4 | 25.7 | 50.4 s | 44 ms | 86.6 s |
| 8 | 23.5 | 65.2 s | 61 ms | 206.3 s |
| 16 | 27.2 | 188.9 s | 108 ms | 440.7 s |
| 32 | 27.5 | 173.1 s | 1031 ms | 651.6 s |

Selection rule: most category wins (agg output tok/s, p95 TTFT, p95 ITL, p95 e2e) at the two highest concurrency levels with >=2 successful layouts; tie -> throughput at highest level. Category wins: {'4x1gpu_replicas [llama.cpp-g0123-layer-b2048-ub2048-fa-np32-monolithic-2c0da296]': 7, '2x2gpu_replicas [llama.cpp-g0123-tensor-b2048-ub2048-fa-np32-monolithic-c7478169]': 1}.

### `interactive`

Fastest measured single-stream decode without speculation (monolithic GPUs [0, 1, 2, 3])

- `interactive-0` GPUs [0, 1, 2, 3] port 18091: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18091 -c 32768 -b 8192 -ub 2048 -ngl 999 -fa on --split-mode tensor --parallel 1 -ctk f16 -ctv f16 -ts 1.0,1.0,1.0,1.0 -cb --metrics --slots --no-webui`

Measured decode: 48.8 tok/s (8192-token prompt, 512 output tokens), TTFT p50 6108 ms, p95 ITL 22.8 ms, p99 ITL 24.9 ms.

### `interactive_speculative`

Opt-in: fastest measured speculative decode (single stream only; not measured under concurrency; measured with -c 4096, larger contexts unmeasured). Greedy output was observed to diverge from the non-speculative baseline on one prompt; validate before production.

- `spec-0` GPUs [0, 1, 2, 3] port 18095: `-m /home/algore/models/qwen3.8-27b-gguf/Qwen3.8-27B-Q4_K_M.gguf --host 127.0.0.1 --port 18095 -c 4096 -b 2048 -ub 3072 -ngl 999 -fa on --split-mode tensor --parallel 1 -ctk f16 -ctv f16 -ts 1.0,1.0,1.0,1.0 -cb --no-cache-prompt --cache-ram 0 --metrics --slots --no-webui --spec-type draft-mtp --spec-draft-n-max 4 --spec-draft-n-min 1`

Measured decode: 98.3 tok/s (512-token prompt, 1024 output tokens), TTFT p50 623 ms, p95 ITL 47.1 ms, p99 ITL 51.0 ms.
Same-config non-speculative baseline: 50.2 tok/s.

See `results/report.md` for every measurement, failure and caveat (all at a 200 W per-GPU power limit).
