"""Verify both sides of the GLSL ES image atomic operations."""

from dataclasses import replace

import pytest

from tools.coverage import execution, gles_compute, gles_image_atomics, probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name="imageAtomicAdd"):
    uint = Type("uint")
    args = (Type("", opaque="uimage2D"), Type("int", (2,)), uint)
    if name == "imageAtomicCompSwap":
        args += (uint,)
    signature = Signature(uint, tuple(Param(t) for t in args))
    feature = Feature(
        "gles", "function", name, signature, group="image-functions", crossgl=name
    )
    native = probes.build(feature, "gles").source
    return Result(feature, "input", "supported", sources=(native, native))


def _run(cases):
    pytest.importorskip("moderngl")
    from tests.coverage.test_linking import _context

    if not _context("opengles"):
        pytest.skip("EGL cannot make an OpenGL ES context here")
    results, used = execution.run(cases, gles_compute.RUNTIME, workers=1)
    assert used == [gles_compute.RUNTIME]
    return results


def test_require_a_known_r32ui_image_and_storage_layout():
    row = _row()
    assert execution.executable(row)
    native = row.sources[0]
    for before, after in (
        ("r32ui", "rgba32ui"),
        ("uimage2D", "uimage3D"),
        ("uint uin", "int uin"),
        ("uint outp", "int outp"),
        ("int iin", "uint iin"),
        ("imageAtomicAdd", "imageAtomicMin"),
        ("imageAtomicAdd(u0, a1, a2)", "0u"),
        ("void main", "uniform float extra;\nvoid main"),
        ("outp[i] = r;", "memoryBarrierImage(); outp[i] = r;"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, bad))
        )


def test_compare_requires_the_current_es_driver():
    pytest.importorskip("moderngl")
    row = _row()
    response = gles_compute.compare(row.sources, ["iin", "uin"], row.feature.name)
    assert "missing ES image context" in response["unrun"]


def test_all_generated_image_atomics_return_and_store_the_expected_words():
    cases = []
    for name in sorted(gles_image_atomics.OPERATIONS):
        row = _row(name)
        native = probes.build(row.feature, "gles")
        imported = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
        probe = probes.build(row.feature, "crossgl")
        for direction, source in (("input", imported), ("output", probe.source)):
            generated = runner.translate(source, ".cgl", "gles", "cgl")
            cases.append(
                replace(row, direction=direction, sources=(native.source, generated))
            )
    for result in _run(cases):
        assert (
            result.runtime == gles_compute.RUNTIME and result.outcome == "supported"
        ), result


def test_detect_old_value_only_updates_wrong_locations_and_corrupt_guards():
    row = _row()
    native = row.sources[0]
    noop = native.replace("imageAtomicAdd(u0, a1, a2)", "imageAtomicOr(u0, a1, 0u)")
    old = native.replace("outp[i] = r;", "outp[i] = r + 1u;")
    extra = native.replace(
        "outp[i] = r;",
        "outp[i] = r; if (i == 0u) imageAtomicExchange(u0, ivec2(0), 0u);",
    )
    guard = native.replace("outp[i] = r;", "outp[i] = r; if (i == 0u) outp[64] = r;")
    moved = native.replace("binding = 8", "binding = 4")
    invalid = native.replace("u0, a1,", "u0, a1.yx,")
    cases = [
        replace(row, sources=(native, test))
        for test in (noop, old, extra, guard, moved)
    ]
    cases.append(replace(row, sources=(invalid, invalid)))
    *wrong, unknown = _run(cases)
    for result, marker in zip(
        wrong, ("texel", "previous", "texel (0, 0)", "outside", execution.REBOUND)
    ):
        assert result.outcome == "wrong" and marker in result.detail, result
    assert not unknown.runtime and "native image atomic" in unknown.unrun
