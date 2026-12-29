"""OpenCL group comparisons check the native launch before judging a translation."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, opencl_groups, probes, runner
from tools.coverage.features import opencl
from tools.coverage.model import Result

HEADER = """
// OpenCL v1.1/1.2/2.0 s6.13.1 - Work-Item Functions
size_t __ovld get_global_linear_id(void);
size_t __ovld get_local_id(uint dimindx);
uint __ovld get_work_dim(void);
// OpenCL v2.0 s6.13.15 - Work-group Functions
int __ovld work_group_all(int);
int __ovld work_group_any(int);
float __ovld work_group_broadcast(float, size_t local_id);
float __ovld work_group_reduce_max(float);
float __ovld work_group_scan_exclusive_min(float);
float __ovld work_group_scan_inclusive_add(float);
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


def _row(name):
    f = FEATURES[name]
    native = probes.build(f, "opencl").source
    probe = probes.build(f, "crossgl")
    translated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
    return Result(f, "output", "supported", sources=(native, translated))


@pytest.mark.parametrize("name", FEATURES)
def test_launch_requires_both_original_group_shapes(name):
    row = _row(name)
    assert execution.executable(row)
    native, translation = row.sources
    for source in (
        translation.replace(", 1, 1)))", ", 2, 1)))"),
        translation.replace("outp[i]", "outp[i + 1]"),
        translation.replace("* outp", "4* outp"),
        "#define i 9\n" + translation,
    ):
        assert source != translation
        assert not execution.executable(replace(row, sources=(native, source)))
    assert not execution.executable(
        replace(row, feature=replace(row.feature, group="other"))
    )


@pytest.mark.parametrize(
    ("before", "after"),
    [
        ("[64]", "[32]"),
        ("[index]", "[index+1]"),
        ("[lane]", "[other]"),
        ("lane < 64u", "lane <= 64u"),
        ("uint index = ((uint)(get_local_linear_id()));", "uint index = 64u;"),
        ("fin[(i + 0u)]", "fin[i + 5u]"),
        ("outp[i] = r", "outp[i] = *((float*)0)"),
    ],
)
def test_unproven_collective_memory_layout_is_not_dispatched(before, after):
    row = _row("work_group_reduce_max")
    native, translation = row.sources
    assert before in translation
    assert not execution.executable(
        replace(row, sources=(native, translation.replace(before, after)))
    )


def test_votes_accept_any_true_word_without_converting_the_unwritten_sentinel():
    empty = execution._UNWRITTEN
    values = np.array([0, 1, 0xFFFFFFFF, empty], np.uint32)
    normalized = opencl_groups.words("work_group_any", values, empty)
    np.testing.assert_array_equal(normalized, [0, 1, 1, empty])
    assert opencl_groups.words("get_global_linear_id", values, empty) is values


@pytest.mark.parametrize(
    ("operation", "identity", "apply"),
    [("min", np.inf, min), ("max", -np.inf, max), ("add", 0.0, sum)],
)
def test_scan_includes_the_first_lane_and_uses_the_exclusive_identity(
    operation, identity, apply
):
    for kind in ("exclusive", "inclusive"):
        name = f"work_group_scan_{kind}_{operation}"
        (values,), raw = opencl_groups.prepare(name, "work-group", execution.THREADS)
        values = values.tolist()
        expected = [
            apply(values[:i]) if i else identity for i in range(len(values) + 1)
        ]
        np.testing.assert_array_equal(
            raw.view(np.float32), expected[1:] if kind == "inclusive" else expected[:-1]
        )


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL"
)
def test_pocl_checks_group_reductions_and_grid_queries_on_both_sides():
    rows = []
    for name, source_change, translated_change in (
        (
            "work_group_reduce_max",
            ("reduce_max", "reduce_min"),
            ("max(result, other)", "min(result, other)"),
        ),
        (
            "get_global_linear_id",
            ("get_global_linear_id()", "get_local_linear_id()"),
            ("((uint)(r))", "((uint)(r+1u))"),
        ),
    ):
        row = _row(name)
        n, t = row.sources
        rows += [
            row,
            replace(row, sources=(n.replace(*source_change), t)),
            replace(row, sources=(n, t.replace(*translated_change))),
        ]
    assert all(execution.executable(row) for row in rows)
    results, _ = execution.run(rows, "opencl-pocl", workers=1)
    for start in (0, 3):
        good, reference, translated = results[start : start + 3]
        assert good.runtime == translated.runtime == "opencl-pocl"
        assert good.outcome == reference.outcome == "supported"
        assert not reference.runtime and opencl_groups.MISMATCH in reference.unrun
        assert translated.outcome == "wrong" and execution.DIVERGED in translated.detail
