"""OpenCL group comparisons check the native launch before judging a translation."""

import os
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    opencl_compute,
    opencl_groups,
    opencl_subgroups,
    probes,
    runner,
)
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
// OpenCL v2.0 s6.13.17 - Sub-groups
#if defined(__opencl_subgroup_builtins)
uint __ovld get_sub_group_size(void);
uint __ovld get_sub_group_local_id(void);
float __ovld sub_group_broadcast(float, uint);
float __ovld sub_group_reduce_add(float);
#endif
#if defined(cl_khr_subgroup_shuffle)
float __ovld sub_group_shuffle(float, uint);
float __ovld sub_group_shuffle_xor(float, uint);
#endif
"""
FEATURES = {f.name: opencl.counterpart(f, set()) for f in opencl.parse(HEADER)}


def _row(name):
    f = FEATURES[name]
    native = probes.build(f, "opencl").source
    probe = probes.build(f, "crossgl")
    translated = runner.translate(probe.source, probe.suffix, "opencl", "cgl")
    return Result(f, "output", "supported", sources=(native, translated))


@pytest.mark.parametrize("name", sorted(set(FEATURES) - {"sub_group_reduce_add"}))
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


def test_subgroup_control_requires_the_actual_lane_map_and_trailing_guard():
    shape = np.full((65, 4), 0xFFFFFFFF, np.uint32)
    shape[:64] = [(0, i, 64, 1) for i in range(64)]
    assert opencl_subgroups._ordered(shape, 64)
    for row, column, value in (
        (63, 1, 62),
        (1, 0, 1),
        (4, 2, 32),
        (7, 3, 2),
        (64, 0, 0),
    ):
        bad = shape.copy()
        bad[row, column] = value
        assert not opencl_subgroups._ordered(bad, 64)


def test_subgroups_require_known_lane_selectors_and_extensions(monkeypatch):
    assert not execution.executable(_row("sub_group_reduce_add"))
    for name in ("work_group_broadcast", "sub_group_shuffle_xor"):
        row = _row(name)
        native, translation = row.sources
        for lane in ("64u", "a0", "0u + 1u"):
            changed = translation.replace("a0, 1u", "a0, " + lane)
            assert changed != translation
            assert not execution.executable(replace(row, sources=(native, changed)))
            assert not execution.executable(
                replace(
                    row, sources=(native.replace("a0, 1u", "a0, " + lane), translation)
                )
            )
    queue = SimpleNamespace(device=SimpleNamespace(extensions="cl_khr_subgroups"))
    monkeypatch.setattr(opencl_subgroups, "_calibrated", lambda *_: True)
    assert opencl_subgroups.available(queue, "get_sub_group_local_id", 64)
    assert not opencl_subgroups.available(queue, "sub_group_broadcast", 64)
    assert not opencl_subgroups.available(queue, "sub_group_shuffle_xor", 64)
    queue.device.extensions += " cl_khr_subgroup_shuffle"
    assert opencl_subgroups.available(queue, "sub_group_shuffle_xor", 64)
    monkeypatch.setattr(opencl_subgroups, "_calibrated", lambda *_: False)
    assert not opencl_subgroups.available(queue, "get_sub_group_local_id", 64)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PyOpenCL"
)
def test_subgroup_kernel_must_report_the_matching_width_and_count():
    import pyopencl as cl

    queue = SimpleNamespace(device=object())
    for width, count in ((32, 2), (32, 1), (64, 2), (64, 1)):

        def info(device, prop, local):
            assert device is queue.device and local == [64]
            props = cl.kernel_sub_group_info
            return {
                props.MAX_SUB_GROUP_SIZE_FOR_NDRANGE: width,
                props.SUB_GROUP_COUNT_FOR_NDRANGE: count,
            }[prop]

        kernel = SimpleNamespace(get_sub_group_info=info)
        assert opencl_subgroups.compatible(queue, kernel, 64) == (
            (width, count) == (64, 1)
        )
    assert not opencl_subgroups.compatible(queue, object(), 64)


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"), reason="requires PoCL"
)
def test_pocl_subgroup_layout_must_match_on_both_sides(monkeypatch):
    row = _row("sub_group_shuffle_xor")
    native, translation = row.sources
    queue = opencl_compute._device()

    def compare(before, after):
        return opencl_compute._compare(
            queue, row.feature.name, row.feature.group, (before, after), lambda: None
        )

    missing = {"unrun": opencl_subgroups.UNAVAILABLE}
    if not opencl_subgroups.available(queue, row.feature.name, execution.THREADS):
        assert compare(native, translation) == missing
        return

    assert compare(native, translation) == {"matched": True}
    wrong = compare(native, translation.replace("a0, 1u", "a0, 0u"))
    assert execution.DIVERGED in wrong["wrong"]
    assert compare(native.replace("a0, 1u", "a0, 0u"), translation) == {
        "unrun": opencl_subgroups.MISMATCH
    }
    for widths in ([False], [True, False]):
        monkeypatch.setattr(opencl_subgroups, "compatible", lambda *_: widths.pop(0))
        assert compare(native, translation) == missing
        assert widths == []
