import numpy as np
import pytest

from src.domain import fixture, grouping, splitting
from src.domain.fixture import sample_rows


@pytest.fixture(scope="module")
def rows():
    return sample_rows()


def _large_rows(count=600):
    """Same geometry generators as the demo fixture, but large enough to leave reserves."""
    rng = np.random.default_rng(99001)
    generated = []
    for i in range(count):
        pattern = int(rng.choice(3, p=(0.43, 0.27, 0.30)))
        sample = rng.normal(fixture.CENTERS[pattern], fixture.SPREADS[pattern])
        span, collapsed, arc, offset = map(float, sample)
        generated.append({
            "id": f"big-fold-{i + 1:04d}", "template_series": f"XY-{i % 6 + 1}",
            "span_mm": round(span, 3), "collapsed_mm": round(collapsed, 3),
            "arc_after_open_mm": round(max(arc, span + 1.0), 3),
            "edge_offset_mm": round(abs(offset), 3),
        })
    return generated


@pytest.fixture(scope="module")
def large_rows():
    return _large_rows()


def test_partition_is_deterministic_and_three_way(rows):
    first, indexes_first = splitting.partition_rows(rows)
    second, indexes_second = splitting.partition_rows(rows)
    assert first == second
    assert indexes_first == indexes_second
    assert set(first) == {row["id"] for row in rows}
    counts = {role: sum(1 for value in first.values() if value == role) for role in splitting.ROLES}
    assert counts[splitting.FIT] <= 420
    assert counts[splitting.HOLDOUT] > 0
    assert counts[splitting.RESERVE] >= 0
    assert sum(counts.values()) == len(rows)


def test_each_series_has_holdout_and_reserve_or_fit_coverage(rows):
    assignments, _ = splitting.partition_rows(rows)
    series = {row["template_series"] for row in rows}
    for name in series:
        roles = {assignments[row["id"]] for row in rows if row["template_series"] == name}
        assert splitting.HOLDOUT in roles


def test_both_arms_share_fit_and_holdout_and_meet_threshold(rows):
    assignments, _ = splitting.partition_rows(rows)
    arms, indexes = grouping.run_arms(rows, assignments)
    assert set(arms) == set(grouping.ARMS)
    assert arms["a"]["xi"] != arms["b"]["xi"]
    for arm in arms.values():
        assert arm["diagnostics"]["fit_rows"] == len(indexes[splitting.FIT])
        assert arm["diagnostics"]["holdout_rows"] == len(indexes[splitting.HOLDOUT])
        assert arm["metrics"]["extracted_families"] >= 2
    winner = grouping.select_winner(arms)
    assert winner in grouping.ARMS
    assert arms[winner]["threshold_met"] is True


def test_winner_prefers_higher_holdout_share_among_qualified():
    arms = {
        "a": {"threshold_met": True, "metrics": {"holdout_supported_share": 0.81, "optics_fit_noise_share": 0.1}},
        "b": {"threshold_met": True, "metrics": {"holdout_supported_share": 0.92, "optics_fit_noise_share": 0.2}},
    }
    assert grouping.select_winner(arms) == "b"


def test_winner_returns_none_when_threshold_fails_everywhere():
    arms = {
        "a": {"threshold_met": False, "metrics": {"holdout_supported_share": 0.40, "optics_fit_noise_share": 0.1}},
        "b": {"threshold_met": False, "metrics": {"holdout_supported_share": 0.69, "optics_fit_noise_share": 0.2}},
    }
    assert grouping.select_winner(arms) is None


def _holdout_with_reserve(rows, assignments):
    series_of = {row["id"]: row["template_series"] for row in rows}
    reserves_by_series = {}
    for identifier, role in assignments.items():
        if role == splitting.RESERVE:
            reserves_by_series.setdefault(series_of[identifier], set()).add(identifier)
    for identifier in sorted(assignments):
        if assignments[identifier] == splitting.HOLDOUT and reserves_by_series.get(series_of[identifier]):
            return identifier
    return None


def test_backfill_uses_same_series_untouched_reserve(large_rows):
    rows = large_rows
    assignments, _ = splitting.partition_rows(rows)
    role_counts = {role: sum(1 for value in assignments.values() if value == role) for role in splitting.ROLES}
    assert role_counts[splitting.RESERVE] > 0
    target = _holdout_with_reserve(rows, assignments)
    assert target is not None
    series = next(row["template_series"] for row in rows if row["id"] == target)
    swaps, shortage = grouping.backfill_candidates(rows, assignments, {target})
    assert shortage == []
    replacement = swaps[target]
    assert assignments[replacement] == splitting.RESERVE
    replacement_row = next(row for row in rows if row["id"] == replacement)
    assert replacement_row["template_series"] == series

    next_assignments = grouping.apply_swaps(assignments, swaps)
    assert next_assignments[target] == splitting.RESERVE
    assert next_assignments[replacement] == splitting.HOLDOUT
    # 除换样对外，其余角色不变；拟合样原样保留。
    for identifier, role in assignments.items():
        if identifier not in (target, replacement):
            assert next_assignments[identifier] == role


def test_backfill_skips_inspected_reserves(large_rows):
    rows = large_rows
    assignments, _ = splitting.partition_rows(rows)
    target = _holdout_with_reserve(rows, assignments)
    assert target is not None
    series = next(row["template_series"] for row in rows if row["id"] == target)
    same_series_reserves = sorted(
        i for i, role in assignments.items()
        if role == splitting.RESERVE
        and next(row["template_series"] for row in rows if row["id"] == i) == series
    )
    inspected = {target, *same_series_reserves}
    swaps, shortage = grouping.backfill_candidates(rows, assignments, inspected)
    assert target in shortage
    assert target not in swaps


def test_small_batch_without_reserve_must_wait(rows):
    assignments, _ = splitting.partition_rows(rows)
    holdout_ids = sorted(i for i, role in assignments.items() if role == splitting.HOLDOUT)
    swaps, shortage = grouping.backfill_candidates(rows, assignments, set(holdout_ids[:1]))
    assert holdout_ids[0] in shortage
    assert swaps == {}


def test_recompute_keeps_fit_sample_unchanged_after_swap(large_rows):
    rows = large_rows
    assignments, _ = splitting.partition_rows(rows)
    target = _holdout_with_reserve(rows, assignments)
    assert target is not None
    swaps, shortage = grouping.backfill_candidates(rows, assignments, {target})
    assert shortage == []
    next_assignments = grouping.apply_swaps(assignments, swaps)
    before_fit = {i for i, role in assignments.items() if role == splitting.FIT}
    after_fit = {i for i, role in next_assignments.items() if role == splitting.FIT}
    assert before_fit == after_fit

    arms_before, _ = grouping.run_arms(rows, assignments)
    arms_after, _ = grouping.run_arms(rows, next_assignments)
    assert arms_after["a"]["diagnostics"]["fit_rows"] == arms_before["a"]["diagnostics"]["fit_rows"]
    assert arms_after["a"]["metrics"]["extracted_families"] >= 2
