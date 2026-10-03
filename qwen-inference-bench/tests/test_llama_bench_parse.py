import json

from src.engines.llama_cpp import parse_llama_bench_json


def test_parse_llama_bench_json_with_cuda_prelude():
    fixture = """ggml_cuda_init: found 1 CUDA devices\n[
      {"model_filename":"m.gguf","n_prompt":512,"n_gen":0,"avg_ts":688.5,"stddev_ts":7.2,"samples_ts":[681.0,696.0]},
      {"model_filename":"m.gguf","n_prompt":512,"n_gen":128,"avg_ts":31.5,"stddev_ts":0.8,"samples_ts":[31.1,31.9]}
    ]\n"""
    rows = parse_llama_bench_json(fixture)
    assert len(rows) == 2
    assert rows[0]["n_prompt"] == 512
    assert rows[0]["avg_ts"] == 688.5
    assert rows[1]["samples_ts"] == [31.1, 31.9]


def test_parse_llama_bench_jsonl():
    fixture = "\n".join(json.dumps({"n_prompt": n, "avg_ts": float(n)}) for n in (128, 256))
    rows = parse_llama_bench_json(fixture)
    assert [r["n_prompt"] for r in rows] == [128, 256]
