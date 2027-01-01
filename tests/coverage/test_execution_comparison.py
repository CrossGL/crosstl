"""The device coverage of a pull request can change while every support score stays fixed."""

from collections import Counter
from copy import deepcopy

import pytest

from tools.coverage.compare import compare

VK = "vulkan-lavapipe"
WARP = "d3d12-warp"


def _row(*probes):
    features = [
        {"name": name, "outcome": "supported", "category": "function", "group": "g"}
        for name in ("a", "b", "c")
    ]
    for name, device in probes:
        feature = next(item for item in features if item["name"] == name)
        feature["runtime"] = ", ".join(filter(None, (feature.get("runtime"), device)))
    return {
        "language": "hlsl",
        "direction": "output",
        "offered": True,
        "score": 100.0,
        "executes": True,
        "features": features,
        "executed": len({name for name, _ in probes}),
        "executions": dict(Counter(device for _, device in probes)),
        "runtime": f"{VK}, {WARP}",
    }


def _report(*rows):
    return {
        "schema": 3,
        "date": "2027-01-01",
        "commit": "f" * 40,
        "backends": list(rows),
    }


def test_compiled_to_executed_counts_a_feature_once_across_devices():
    before = _report(_row())
    after = _report(_row(("b", VK), ("b", WARP), ("c", VK)))
    copy = deepcopy(after)
    text = compare(before, after)
    assert "every score is unchanged" in text
    assert "| HLSL output | 0 | 2 | 2 | 0 |" in text
    assert "coverage is unchanged" not in text
    assert "change outcome" not in text
    assert compare(after, before).count("| HLSL output | 2 | 0 | 0 | 2 |") == 1
    assert after == copy


def test_equal_totals_can_hide_a_lost_execution():
    before = _report(_row(("a", VK), ("b", VK)))
    after = _report(_row(("b", VK), ("c", VK)))
    assert "| HLSL output | 2 | 2 | 1 | 1 |" in compare(before, after)
    assert "coverage is unchanged" in compare(before, before)
    assert "coverage is unchanged" in compare(
        before, _report(_row(("b", WARP), ("a", VK)))
    )


def test_outcome_regressions_keep_their_own_list_and_limit():
    after = _row(("b", VK))
    after["features"][0]["outcome"] = "wrong"
    after["score"] = 66.7
    text = compare(_report(_row()), _report(after), limit=1)
    assert "1 of them for the worse" in text
    assert "supported → wrong" in text
    assert "| HLSL output | 0 | 1 | 1 | 0 |" in text
    assert "66.7 %" in text


@pytest.mark.parametrize(
    "invalid",
    [
        {"executes": False},
        {"executed": True},
        {"executed": 0, "executions": {}},
        {"executed": 2},
        {"executions": {VK: True}},
        {"executions": {VK: 3}},
        {"runtime": []},
        {"executions": None},
        {"runtime": WARP},
    ],
)
def test_inconsistent_or_unmeasured_totals_do_not_claim_gains_or_losses(invalid):
    row = _row(("a", VK)) | invalid
    before, after = _report(row), _report(_row())
    assert "Features run on a device" not in compare(before, after)
    assert "Features run on a device" not in compare(after, before)


def test_a_skipped_backend_and_an_old_report_without_evidence_are_not_zero():
    old = _row(("a", VK))
    current = _row()
    del current["executes"]
    assert "Features run on a device" not in compare(_report(old), _report(current))
    assert "Features run on a device" not in compare(_report(old), _report())
    assert "Features run on a device" not in compare(_report(), _report(old))


def test_duplicate_names_cannot_create_a_loss_or_hide_a_gain():
    row = _row(("a", VK))
    row["features"][1]["name"] = "a"
    assert "Features run on a device" not in compare(_report(row), _report(_row()))


def test_only_per_feature_runtime_evidence_can_change_the_table():
    old = _report(_row(("a", VK)))
    claimed = _row(("a", VK))
    del claimed["features"][0]["runtime"]
    claimed["executed_names"] = ["b", "c"]
    assert "Features run on a device" not in compare(old, _report(claimed))
    assert "Features run on a device" not in compare(_report(_row()), _report(claimed))


def test_contradictory_failure_or_unrun_cannot_count_as_an_execution():
    before = _report(_row())
    for evidence in (
        {"unrun": [f"on {VK}, missing input"]},
        {"runtime_failures": {VK: "timeout"}},
    ):
        row = _row(("a", VK))
        row["features"][0].update(evidence)
        assert "Features run on a device" not in compare(before, _report(row))


@pytest.mark.parametrize(
    "invalid", [{"executions": {VK: 1}}, {"runtime": None}, {"executions": {VK: False}}]
)
def test_inconsistent_zero_does_not_show_a_loss(invalid):
    old = _report(_row(("a", VK)))
    new = _row() | invalid
    assert "Features run on a device" not in compare(old, _report(new))


def test_aggregate_counts_are_not_accepted_if_the_device_breakdown_disagrees():
    row = _row(("a", VK), ("a", WARP))
    row["executions"][WARP] = 2
    assert "Features run on a device" not in compare(_report(_row()), _report(row))


@pytest.mark.parametrize(
    "invalid", [{"outcome": None}, {"runtime": False}, {"name": ""}]
)
def test_a_malformed_feature_is_not_a_recorded_loss(invalid):
    row = _row()
    row["features"][0].update(invalid)
    assert "Features run on a device" not in compare(
        _report(_row(("a", VK))), _report(row)
    )


def test_runtime_and_feature_text_are_never_inserted_in_the_device_table():
    before, after = _row(), _row(("b", VK))
    for row in before, after:
        row["features"][1]["name"] = "<b>@maintainer</b>"
    text = compare(_report(before), _report(after))
    assert "| HLSL output | 0 | 1 | 1 | 0 |" in text
    assert "@maintainer" not in text
    assert VK not in text
