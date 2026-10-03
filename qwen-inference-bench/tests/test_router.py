from src.router.router import RouterState, WorkerState, RouterThresholds, decide, estimate_prompt_tokens


def test_large_prompt_routes_to_pd_when_decode_available():
    state = RouterState(pd_decode=WorkerState(free_slots=2, decode_load=0))
    d = decide(20000, 128, state, RouterThresholds(large_prompt_tokens=16000, long_output_tokens=1024))
    assert d.target == "pd"
    assert "large prompt" in d.reason


def test_pd_blocked_by_decode_load_falls_back_to_mono():
    state = RouterState(pd_decode=WorkerState(free_slots=2, decode_load=9))
    d = decide(20000, 128, state, {"large_prompt_tokens": 16000, "decode_load_threshold": 4})
    assert d.target == "monolithic"


def test_long_output_routes_to_less_loaded_alternate():
    state = RouterState(monolithic=WorkerState(in_flight=4), alternate=WorkerState(in_flight=1))
    d = decide(1000, 2048, state, {"long_output_tokens": 1024})
    assert d.target == "alternate"


def test_estimate_prompt_tokens_from_chat():
    assert estimate_prompt_tokens({"messages": [{"role": "user", "content": "a" * 400}]}) == 100


def test_pool_least_in_flight_and_prefix_affinity():
    from src.router.router import UpstreamPool
    pool = UpstreamPool(["http://a", "http://b"])
    pool.acquire("http://a")
    assert pool.pick() == "http://b"
    key = "shared prefix " * 100
    first = pool.pick(key, slack=2)
    assert all(pool.pick(key, slack=2) == first for _ in range(3))
    for _ in range(4):
        pool.acquire(first)
    other = "http://b" if first == "http://a" else "http://a"
    assert pool.pick(key, slack=2) == other


def test_thresholds_ignore_unknown_keys():
    th = RouterThresholds.from_any({"large_prompt_tokens": 10, "very_large_prompt_tokens": 99})
    assert th.large_prompt_tokens == 10
