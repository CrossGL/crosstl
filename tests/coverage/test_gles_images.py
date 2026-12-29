"""Verify image atomics, storage writes and read-modify-write operations in GLSL ES."""

from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    gles_compute,
    gles_image_functions,
    gles_images,
    probes,
    runner,
)
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _atomic(name):
    uint = Type("uint")
    args = (Type("", opaque="uimage2D"), Type("int", (2,)), uint)
    if name == "imageAtomicCompSwap":
        args += (uint,)
    signature = Signature(uint, tuple(Param(t) for t in args))
    return Feature(
        "gles", "function", name, signature, group="image-functions", crossgl=name
    )


def _row(name="imageAtomicAdd"):
    feature = (
        _atomic(name)
        if name in gles_images.OPERATIONS
        else Feature("gles", "resource", name, None)
    )
    if name in gles_images.FUNCTIONS:
        feature = Feature(
            "gles",
            "function",
            name,
            gles_image_functions.SIGNATURES[name],
            group="image-functions",
            crossgl=name,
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


def test_all_generated_image_probes_return_and_store_the_expected_words():
    cases = []
    for name in sorted(gles_images.PROBES):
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
    assert not unknown.runtime and "native image probe" in unknown.unrun


def test_storage_image_probe_checks_the_loaded_texel_and_both_images():
    cases = []
    for name, before, after in (
        ("array-of-images", "imageLoad(img[0]", "imageLoad(img[1]"),
        (
            "array-of-images",
            "outp[i] = 0.0;",
            "imageStore(img[0], ivec2(1, 0), vec4(0.0)); outp[i] = 0.0;",
        ),
        (
            "read-write-image",
            "imageLoad(img, ivec2(0, 0))",
            "imageLoad(img, ivec2(1, 0))",
        ),
        ("integer-storage-image", "uint(fin[i])", "uint(fin[i] + 1.0)"),
        ("unorm-storage-image", "vec4(fin[i])", "vec4(fin[i], fin[i], fin[i], 0.5)"),
        ("storage-image", "ivec2(0, 0)", "ivec2(1, 0)"),
    ):
        row = _row(name)
        native = row.sources[0]
        fault = native.replace(before, after)
        assert native != fault
        cases.append(replace(row, sources=(native, fault)))
    for result in _run(cases):
        assert result.outcome == "wrong" and execution.DIVERGED in result.detail, result


def test_format_single_invocation_and_storage_image_reference_are_mandatory():
    row = _row("storage-image")
    native = row.sources[0]
    changed_format = native.replace("rgba32f", "rgba8")
    extra_word = native.replace("outp[i] = 0.0;", "outp[i] = 0.0; outp[1] = 0.0;")
    wrong = native.replace("vec4(fin[i])", "vec4(0.0)")
    moved, guard, invalid = _run(
        [
            replace(row, sources=(native, changed_format)),
            replace(row, sources=(native, extra_word)),
            replace(row, sources=(wrong, wrong)),
        ]
    )
    assert moved.outcome == "wrong" and execution.REBOUND in moved.detail
    assert guard.outcome == "wrong" and "outside" in guard.detail
    assert not invalid.runtime and "native image probe" in invalid.unrun


@pytest.mark.parametrize("name", sorted(gles_images.LAYERED))
def test_storage_requires_the_matching_compute_resource(name):
    row = _row(name)
    assert execution.executable(row)
    for fields in (
        dict(category="function"),
        dict(signature=_atomic("imageAtomicAdd").signature),
        dict(stage="fragment"),
        dict(target="vulkan"),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **fields))
        )
    native = row.sources[0]
    for before, after in (
        ("rgba32f", "rgba8"),
        ("binding = 4", "binding = 6"),
        ("writeonly ", ""),
        ("local_size_x = 1", "local_size_x = 2"),
        ("outp[i] = 0.0;", "imageStore(img, 0, vec4(0.0)); outp[i] = 0.0;"),
        ("void main", "uniform float extra;\nvoid main"),
    ):
        bad = native.replace(before, after)
        assert bad != native and not execution.executable(
            replace(row, sources=(bad, bad))
        )
    for other in gles_images.LAYERED | {"storage-image"}:
        if name != other:
            assert not execution.executable(replace(row, sources=_row(other).sources))


def test_storage_checks_all_layers_texels_channels_and_untouched_words():
    cases = []
    for name, at, other in (
        ("storage-image-3d", "ivec3(0, 0, 0)", "ivec3(0, 0, 2)"),
        ("storage-image-array", "ivec3(0, 0, 1)", "ivec3(0, 0, 0)"),
        ("storage-texel-buffer", "0", "6"),
    ):
        row = _row(name)
        native = row.sources[0]
        moved = native.replace(f"img, {at},", f"img, {other},")
        extra = native.replace(
            "outp[i] = 0.0;", f"imageStore(img, {other}, vec4(0.0)); outp[i] = 0.0;"
        )
        channel = native.replace("vec4(fin[i])", "vec4(fin[i], fin[i], 0.0, fin[i])")
        guard = native.replace("outp[i] = 0.0;", "outp[i] = 0.0; outp[1] = 0.0;")
        binding = native.replace("binding = 4", "binding = 5")
        fmt = native.replace("rgba32f", "rgba8")
        for fault in (moved, extra, channel, guard, binding, fmt):
            assert native != fault
            cases.append(replace(row, sources=(native, fault)))
        cases.append(replace(row, sources=(moved, moved)))
    results = _run(cases)
    markers = [
        "texel",
        "texel",
        "texel",
        "outside",
        execution.REBOUND,
        execution.REBOUND,
    ]
    for i in range(0, len(cases), 7):
        for result, marker in zip(results[i : i + 6], markers):
            assert result.outcome == "wrong" and marker in result.detail, result
        invalid = results[i + 6]
        assert not invalid.runtime and "native image probe" in invalid.unrun


@pytest.mark.parametrize("name", sorted(gles_images.FUNCTIONS))
def test_rgba_image_functions_require_the_exact_compute_signature_and_layout(name):
    row = _row(name)
    native = row.sources[0]
    access = "writeonly" if name == "imageStore" else "readonly"
    assert execution.executable(row)
    assert f"layout(rgba32f, binding = 8) uniform highp {access} image2D u0;" in native
    assert (
        "layout(rgba32f) uniform image2D u0;" in probes.build(
            row.feature, "crossgl"
        ).source
    )
    for fields in (
        dict(category="resource"),
        dict(stage="vertex"),
        dict(target="vulkan"),
        dict(signature=_atomic("imageAtomicAdd").signature),
        dict(counterpart=row.feature.signature),
    ):
        assert not execution.executable(
            replace(row, feature=replace(row.feature, **fields))
        )
    for before, after in (
        ("rgba32f", "r32f"),
        (access + " ", ""),
        ("image2D", "image3D"),
        ("binding = 8", "binding = 4"),
        ("local_size_x = 1", "local_size_x = 2"),
        ("outp[]", "extra[]"),
        (name + "(u0", "wrong(u0"),
        ("void main", "uniform float extra;\nvoid main"),
    ):
        bad = native.replace(before, after)
        assert native != bad and not execution.executable(
            replace(row, sources=(bad, bad))
        )


def test_rgba_images_check_all_channels_both_extents_and_array_strides():
    cases = []
    for name, before, after in (
        ("imageLoad", "outp[i] = r;", "outp[i] = r.wzyx;"),
        ("imageLoad", "imageLoad(u0, a1)", "imageLoad(u0, a1.yx)"),
        ("imageLoad", "outp[i] = r;", "outp[i] = r; if (i == 63u) outp[i].w = 1.0;"),
        ("imageSize", "outp[i] = r;", "outp[i] = r.yx;"),
        ("imageSize", "outp[i] = r;", "outp[i] = ivec2(r.x, 69);"),
        ("imageStore", "imageStore(u0, a1, a2);", "imageStore(u0, a1, a2.wxyz);"),
        ("imageStore", "imageStore(u0, a1, a2);", "imageStore(u0, a1.yx, a2);"),
        (
            "imageStore",
            "outp[i] = 0u;",
            "if (i==0u) imageStore(u0, ivec2(0), a2); outp[i] = 0u;",
        ),
    ):
        row = _row(name)
        native = row.sources[0]
        fault = native.replace(before, after)
        assert native != fault
        cases.append(replace(row, sources=(native, fault)))
        cases.append(replace(row, sources=(fault, fault)))
    results = _run(cases)
    assert len(results) == len(cases)
    for wrong, failed in zip(results[::2], results[1::2]):
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail, wrong
        assert not failed.runtime and failed.outcome == "supported", failed
        if failed.sources[0].count("imageStore(") == 2:
            # Extra writes are a translated fault, outside the native contract.
            assert not execution.executable(failed)
        else:
            assert "native image probe failed the host check" in failed.unrun, failed


def test_rgba_images_check_vector_output_guards_and_uniform_unit():
    cases = []
    for name in sorted(gles_images.FUNCTIONS):
        row = _row(name)
        native = row.sources[0]
        moved = native.replace("binding = 8", "binding = 1")
        extra = native.replace(
            "outp[i] = r;", "outp[i] = r; if (i==63u) outp[64]=r;"
        ).replace("outp[i] = 0u;", "outp[i] = 0u; if (i==63u) outp[64]=1u;")
        assert native != moved and native != extra
        cases += [replace(row, sources=(native, x)) for x in (moved, extra)]
    results = _run(cases)
    assert len(results) == len(cases)
    for rebound, guard in zip(results[::2], results[1::2]):
        assert (
            rebound.outcome == "wrong" and execution.REBOUND in rebound.detail
        ), rebound
        assert guard.outcome == "wrong" and "outside" in guard.detail, guard
