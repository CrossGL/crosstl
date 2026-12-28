"""A shared refusal may be expensive across targets without a single slow wall clock."""

from __future__ import annotations

import pytest

from tools.tracker import engine, text
from tools.tracker.model import items_of

from .test_corpus_issues import changes, findings, issued
from .test_sources import cell, refused_type


def repeated(*times, unit="a.cu"):
    return [
        cell(
            unit,
            target,
            message=refused_type("T", target),
            diagnosticCode="project.translate.undeclared-type",
            seconds=6,
            cpuSeconds=cpu,
        )
        for target, cpu in zip(("glsl", "hlsl", "metal", "spirv"), times)
    ]


def latency(records):
    return [
        f
        for scan in findings(records)
        for f in scan.findings
        if f.key == "latency/cuda"
    ]


def test_common_refusal_costs_extend_one_performance_report_with_a_real_link():
    rows = repeated(3, 3.1, 3.2, 3.3)
    existing = issued(findings(repeated(1, 1, 1, 1)))
    (refusal,) = (i for i in existing if i.key != "corpus/cuda")
    (report,) = latency(rows)
    assert report.references == (refusal.key,)
    assert "--units a.cu --targets glsl,hlsl,metal,spirv" in report.body
    assert report.body.count("over 2.50 CPU s") == 4
    assert items_of(report.body) == {"time/cpu/" + r["cell"] for r in rows}
    assert engine.plan(findings(rows), existing, new=0) == ([], 1)
    (action,), waiting = engine.plan(findings(rows), existing, new=1)
    assert action.kind == "create" and action.key == report.key and waiting == 0
    assert f"#{refusal.number}" in action.body
    current = engine.applied(existing, [(action, 123, 321)])
    jitter = repeated(2.9, 3.7, 3.15, 3)
    assert engine.plan(findings(jitter[::-1]), current) == ([], 0)


def test_repeated_cpu_costs_do_not_displace_individual_wall_time_or_timeout_reports():
    slow = cell("b.cu", "glsl", "timeout", seconds=300)
    old = issued(findings(repeated(1, 1, 1) + [slow]))
    rows = repeated(4, 4, 4) + [slow]
    (report,) = latency(rows)
    assert report.weight == 2
    assert "--units b.cu --targets glsl" in report.body
    assert "--units a.cu --targets glsl,hlsl,metal" in report.body
    assert "time/" + slow["cell"] in items_of(report.body)
    assert changes(findings(rows), old, "edit") == {report.key}
    # Count the program once. A timeout on another target cannot hide the CPU cost.
    (same,) = latency(repeated(4, 4, 4) + [cell("a.cu", "spirv", "timeout")])
    assert same.weight == 1 and same.references == report.references
    assert "--units a.cu --targets spirv" in same.body
    assert "--units a.cu --targets glsl,hlsl,metal" in same.body
    assert same.body.count("over 3.33 CPU s") == 3


def test_distinct_refusals_on_one_program_keep_their_own_targets_limits_and_links():
    rows = repeated(4, 4, 4) + [
        cell(
            "a.cu",
            target,
            message="unsupported parameter type",
            diagnosticCode="project.translate.parameter-type",
            seconds=3,
            cpuSeconds=2.6,
        )
        for target in ("spirv", "rust", "slang", "wgsl")
    ]
    (report,) = latency(rows)
    assert report.weight == 1 and "For 1 program," in report.body
    assert items_of(report.body) == {"time/cpu/" + r["cell"] for r in rows}
    lines = [
        line
        for line in report.body.splitlines()
        if line.startswith("| ") and "a.cu" in line
    ]
    assert len(lines) == len(report.references) == 2
    for code, limit, n in (
        ("undeclared-type", "3.33", 3),
        ("parameter-type", "2.50", 4),
    ):
        (line,) = (line for line in lines if f"project.translate.{code}" in line)
        assert line.count(f"over {limit} CPU s") == line.count("CPU s") == n
    existing = issued(findings([dict(r, cpuSeconds=1) for r in rows]))
    (action,), _ = engine.plan(findings(rows), existing)
    assert all(
        f"#{i.number}" in action.body for i in existing if i.key in report.references
    )
    current = engine.applied(existing, [(action, 100, 101)])
    assert engine.plan(findings(rows[::-1]), current) == ([], 0)


def test_displayed_lower_bound_never_rounds_up_past_a_measured_cpu_time():
    rows = [
        cell("a.cu", target, message="refusal", seconds=2, cpuSeconds=1.668)
        for target in ("glsl", "hlsl", "metal", "spirv", "wgsl", "slang")
    ]
    (report,) = latency(rows)
    assert report.body.count("over 1.66 CPU s") == 6


@pytest.mark.parametrize(
    "times",
    [
        (7, 7),
        (0.1, 0.1, 9.9),
        (2.5, 2.5, 2.5, 2.5),
        (4, 4, None),
        (4, 4, True),
        (4, 4, "4"),
        (4, 4, float("nan")),
        (4, 4, float("inf")),
    ],
)
def test_repeated_time_needs_three_independent_valid_cpu_measurements(times):
    assert not latency(repeated(*times))


@pytest.mark.parametrize(
    "change",
    [
        {"feasibility": "infeasible"},
        {"outcome": "usable"},
        {"outcome": "worker-crash"},
        {"outcome": "harness-error"},
        {"outcome": "unvalidated"},
        {"diagnosticCode": None},
        {"diagnosticCode": "project.translate.other"},
        {"message": "unrelated problem"},
        {"seconds": None},
    ],
)
def test_different_causes_missing_clocks_and_unavailable_checks_do_not_combine(change):
    rows = repeated(4, 4, 4)
    rows[-1].update(change)
    assert not latency(rows)


def test_partial_or_noisy_reruns_cannot_hide_a_previous_cpu_problem():
    (issue,) = (
        i for i in issued(findings(repeated(4, 4, 4))) if i.key == "latency/cuda"
    )
    for rows in (
        repeated(1, 1),
        repeated(0.1, 0.1, None),
        repeated(3, 4, 4),
        [dict(r, outcome="worker-crash") for r in repeated(1, 1, 1)],
        [dict(r, diagnosticCode=None) for r in repeated(1, 1, 1)],
    ):
        assert not changes(findings(rows), [issue], "close")
    for rows in (
        repeated(1, 1, 1),
        [dict(r, outcome="usable") for r in repeated(1, 1, 1)],
    ):
        assert changes(findings(rows), [issue], "close") == {issue.key}


def test_same_target_or_different_units_are_never_repetitions():
    rows = repeated(5, 5)
    assert not latency(rows + rows)
    assert not latency(rows + repeated(5, 5, unit="b.cu"))


def test_fast_extra_target_does_not_mask_three_costly_diagnoses():
    rows = repeated(4, 4, 4, 0.2)
    (report,) = latency(rows)
    assert items_of(report.body) == {"time/cpu/" + r["cell"] for r in rows[:3]}
    assert "spirv" not in report.body
    assert len(report.body) <= text.BODY_LIMIT


def test_large_group_keeps_all_cpu_markers_and_the_reproduction_command():
    import hashlib

    rows = [
        record
        for index in range(300)
        for record in repeated(
            4, 4, 4, unit=hashlib.sha256(str(index).encode()).hexdigest() + ".cu"
        )
    ]
    (report,) = latency(rows)
    assert len(report.body) <= text.BODY_LIMIT
    assert "### Reproduce" in report.body and "--workers 1" in report.body
    assert items_of(report.body) == {"time/cpu/" + r["cell"] for r in rows}
