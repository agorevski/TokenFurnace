from src.metrics.latency import percentile, summarize


def test_summarize_empty_and_singleton():
    empty = summarize([])
    assert empty["n"] == 0
    assert empty["mean"] is None
    one = summarize([42])
    assert one["n"] == 1
    assert one["mean"] == 42
    assert one["stdev"] == 0.0
    assert one["p95"] == 42


def test_percentiles_linear_interpolation_and_stdev():
    vals = [1, 2, 3, 4]
    assert percentile(vals, 50) == 2.5
    assert percentile(vals, 95) == 3.8499999999999996
    s = summarize(vals)
    assert s["median"] == 2.5
    assert round(float(s["stdev"]), 6) == 1.290994
    assert s["min"] == 1
    assert s["max"] == 4
