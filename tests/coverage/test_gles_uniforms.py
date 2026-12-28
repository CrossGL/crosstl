"""Check GLSL ES uniform layouts and values in the driver's linked programs."""

from dataclasses import replace

import pytest

from tools.coverage import execution, gles_compute, probes, runner
from tools.coverage.model import Feature, Result


def _row(name="uniform-buffer"):
    feature = Feature("gles", "resource", name, None)
    native = probes.build(feature, "gles").source
    return Result(feature, "output", "supported", sources=(native, native))


def _run(cases):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    return results


def test_dispatch_only_the_expected_uniform_layout():
    case = _row()
    source = case.sources[0]
    assert execution.executable(case)
    for changed in (
        source.replace("binding = 3", "binding = 0"),
        source.replace("std140", "shared"),
        source.replace("void main", "uniform float unused;\nvoid main"),
        source.replace(
            "void main",
            "layout(std140, binding = 4) uniform More { float f; };\nvoid main",
        ),
        source.replace("void main", "shared float data;\nvoid main"),
        source.replace("float scale;", "sampler2D tex;"),
    ):
        assert not execution.executable(replace(case, sources=(changed, changed)))


def test_compile_and_run_generated_uniform_programs():
    cases = []
    for name in (
        "uniform-integer-vector",
        "uniform-array",
        "uniform-struct-copy",
        "uniform-matrix3",
        "uniform-row-major-non-square",
        "uniform-bool",
        "uniform-bool-vector",
    ):
        case = _row(name)
        probe = probes.build(case.feature, "crossgl")
        translated = runner.translate(probe.source, probe.suffix, "gles", "cgl")
        cases.append(replace(case, sources=(case.sources[0], translated)))
    for result in _run(cases):
        assert (
            result.runtime == gles_compute.RUNTIME and result.outcome == "supported"
        ), result


def test_uniform_values_and_guards_are_checked_on_every_launch():
    case = _row()
    native = case.sources[0]
    # The first scale is 2.5. Clamping that value would pass a one-launch comparison.
    frozen = native.replace("* scale;", "* max(scale, 2.5);")
    moved = native.replace("float scale;", "float gap; float scale;")
    overflow = native.replace(
        "* scale;", "* scale; if (i == 0u && scale < 2.0) outp[64] = scale;"
    )
    changed = native.replace("* scale;", "* scale; if (scale < 2.0) fin[i] = 5.0;")
    cases = [
        replace(case, sources=(native, target))
        for target in (frozen, moved, overflow, changed)
    ]
    cases.append(replace(case, sources=(frozen, frozen)))
    wrong, offset, guard, input_write, invalid = _run(cases)
    for result in (wrong, offset):
        assert result.outcome == "wrong" and execution.DIVERGED in result.detail
    for result in (guard, input_write):
        assert (
            result.outcome == "wrong" and "outside its output buffer" in result.detail
        )
    assert not invalid.runtime and "did not respond" in invalid.unrun


def test_changed_and_missing_uniform_blocks_are_visible_after_a_good_reference():
    case = _row()
    native = case.sources[0]
    missing = native.replace(
        "layout(std140, binding = 3) uniform Params {\n    float scale;\n};",
        "const float scale = 2.5;",
    )
    shifted = native.replace("binding = 3", "binding = 4")
    larger = native.replace("float scale;", "vec4 gap; float scale;")
    oversized = native.replace("float scale;", "mat4 gap; float scale;")
    cases = [
        replace(case, sources=(native, target)) for target in (missing, shifted, larger)
    ]
    cases.append(replace(case, sources=(oversized, oversized)))
    *wrong, invalid = _run(cases)
    for result in wrong:
        assert result.outcome == "wrong" and execution.REBOUND in result.detail
    assert not invalid.runtime and "uniform block size" in invalid.unrun


def test_boolean_and_matrix_layout_errors_change_the_results():
    cases = []
    for name, before, after in (
        ("uniform-bool", "b1 && !b0", "b1"),
        ("uniform-bool-vector", "c.w && g.y", "c.w"),
        ("uniform-row-major-array", "row_major", "column_major"),
    ):
        case = _row(name)
        native = case.sources[0]
        cases.append(replace(case, sources=(native, native.replace(before, after))))
    for result in _run(cases):
        assert result.outcome == "wrong" and execution.DIVERGED in result.detail
