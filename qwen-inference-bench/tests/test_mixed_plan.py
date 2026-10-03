from src.benchmarks.concurrency import WorkloadClass, plan_mixed_levels
from src.results import STATUS_SKIPPED, STATUS_SUCCESS


def test_plan_mixed_levels_drops_infeasible_classes():
    classes = [
        WorkloadClass("small", 2048, 256, 50),
        WorkloadClass("large", 32768, 1024, 15),
        WorkloadClass("very_large", 65536, 2048, 5),
    ]
    plans = plan_mixed_levels(131072, classes, [1, 2, 32])
    assert plans[0]["status"] == STATUS_SUCCESS
    assert {c["name"] for c in plans[0]["classes"]} == {"small", "large", "very_large"}
    assert {c["name"] for c in plans[1]["classes"]} == {"small", "large", "very_large"}
    assert {c["name"] for c in plans[1]["dropped_classes"]} == set()
    assert plans[2]["status"] == STATUS_SUCCESS
    assert {c["name"] for c in plans[2]["classes"]} == {"small", "large", "very_large"}


def test_plan_mixed_levels_skips_when_nothing_fits():
    plans = plan_mixed_levels(1024, [WorkloadClass("small", 2048, 256)], [1])
    assert plans[0]["status"] == STATUS_SKIPPED
    assert "no classes fit" in plans[0]["reason"]


def test_plan_mixed_levels_unified_budget_checks_total_footprint():
    classes = [
        WorkloadClass("small", 2048, 256, 50),
        WorkloadClass("large", 32768, 1024, 15),
        WorkloadClass("very_large", 65536, 2048, 5),
    ]
    plans = plan_mixed_levels(131072, classes, [1, 2, 32], kv_unified=True)
    assert plans[0]["status"] == STATUS_SUCCESS
    assert {c["name"] for c in plans[0]["classes"]} == {"small", "large", "very_large"}
    assert plans[1]["status"] == STATUS_SUCCESS
    assert plans[2]["status"] == STATUS_SKIPPED
    assert "unified ctx_budget_tokens" in plans[2]["reason"]
