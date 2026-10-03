from src.benchmarks.prefix_cache import cache_hit_rate_from_timings


def test_cache_hit_rate_from_llama_timings():
    assert cache_hit_rate_from_timings({"cache_n": 80, "prompt_n": 20}) == 0.8
    assert cache_hit_rate_from_timings({"cache_n": 16384, "prompt_n": 0}) == 1.0


def test_cache_hit_rate_from_openai_usage_details():
    usage = {"prompt_tokens": 200, "prompt_tokens_details": {"cached_tokens": 50}}
    assert cache_hit_rate_from_timings({}, usage) == 0.25


def test_cache_hit_rate_missing_is_none():
    assert cache_hit_rate_from_timings({"prompt_n": 0}) is None
