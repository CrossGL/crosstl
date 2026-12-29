"""Exercise GLSL ES 2D texture data, dimensions and reflected texture units."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, gles_compute, gles_samplers, probes, runner
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _row(name):
    vec2, ivec2 = Type("float", (2,)), Type("int", (2,))
    parameters = {
        "texelFetch": (ivec2, Type("int")),
        "textureSize": (Type("int"),),
        "textureGather": (vec2,),
        "textureProjGrad": (Type("float", (3,)), vec2, vec2),
        "textureLod": (vec2, Type("float")),
    }
    if name in parameters:
        params = (Type("", opaque="sampler2D"), *parameters[name])
        result = ivec2 if name == "textureSize" else Type("float", (4,))
        signature = Signature(result, tuple(Param(t) for t in params))
        feature = Feature("gles", "function", name, signature, crossgl=name)
    else:
        feature = Feature("gles", "resource", name, None)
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


def test_only_known_texture_resources_are_dispatched():
    case = _row("sampled-texture")
    assert execution.executable(case)
    native = case.sources[0]
    for extra in (
        "uniform float scale;",
        "layout(binding = 4) uniform sampler2D other;",
        "shared float tile[4];",
    ):
        source = native.replace("void main", extra + "\nvoid main")
        assert not execution.executable(replace(case, sources=(source, source)))
    for name in (
        "texture-3d",
        "texture-cube",
        "texture-2d-array",
        "texture-cube-array",
        "texel-buffer",
    ):
        row = _row(name)
        assert execution.executable(row)
        assert not execution.executable(replace(case, sources=row.sources))
    # Storage images have their own dispatch, never the sampler contract.
    for name in (
        "storage-image",
        "storage-texel-buffer",
        "storage-image-array",
        "storage-image-3d",
    ):
        storage = _row(name)
        assert execution.executable(storage)
        assert not execution.executable(replace(case, sources=storage.sources))


def test_texel_fetch_uses_valid_coordinates_at_every_mip_and_projection_is_defined():
    values = gles_samplers.inputs("texelFetch", ["iin"])
    x, y, level = (values[i : i + execution.THREADS] for i in range(3))
    assert set(level) == {0, 1, 2}
    assert (x >= 0).all() and (x < (32 >> level)).all()
    assert (y >= 0).all() and (y < (16 >> level)).all()
    projected = gles_samplers.inputs("textureProjGrad", ["fin"])
    assert np.isfinite(projected).all() and np.all(projected != 0)


def test_compiled_native_and_generated_texture_programs():
    cases = []
    for name in (
        "textureLod",
        "texelFetch",
        "textureSize",
        "textureGather",
        "textureProjGrad",
        "sampled-texture",
        "array-of-textures",
        "array-of-textures-loop-index",
        "texture-argument",
        "texture-in-helper",
        "texture-3d",
        "texture-cube",
        "texture-2d-array",
        "texture-cube-array",
        "texel-buffer",
    ):
        row = _row(name)
        native = probes.build(row.feature, "gles")
        imported = runner.translate(
            native.source, native.suffix, "cgl", runner.INPUT_BACKENDS["gles"]
        )
        probe = probes.build(row.feature, "crossgl")
        for direction, source in (("input", imported), ("output", probe.source)):
            translated = runner.translate(source, ".cgl", "gles", "cgl")
            cases.append(
                replace(row, direction=direction, sources=(native.source, translated))
            )
    for checked in _run(cases):
        assert (
            checked.runtime == gles_compute.RUNTIME and checked.outcome == "supported"
        ), checked


def test_both_texture_unit_contracts_and_array_cardinality():
    row = _row("array-of-textures")
    native = row.sources[0]
    output = native.replace("binding = 3", "binding = 0")
    too_many = native.replace("tex[2]", "tex[3]")
    too_many = too_many.replace("tex[1],", "tex[2],")
    for wrong in _run(
        [
            replace(row, direction="output"),
            replace(row, sources=(native, output)),
            replace(row, sources=(native, too_many)),
        ]
    ):
        assert wrong.outcome == "wrong" and execution.REBOUND in wrong.detail


def test_mip_coordinates_channels_and_invalid_native_results():
    cases = []
    for name, before, after in (
        ("textureLod", "u0, a1, a2", "u0, a1, 0.0"),
        ("textureSize", "u0, a1", "u0, 0"),
        ("texelFetch", "u0, a1, a2", "u0, a1.yx, a2"),
        ("array-of-textures", "0.0).y;", "0.0).z;"),
        ("sampled-texture", "0.0).x;", "0.0).w;"),
    ):
        row = _row(name)
        native = row.sources[0]
        changed = native.replace(before, after)
        assert native != changed
        cases.append(replace(row, sources=(native, changed)))
    row = _row("sampled-texture")
    native = row.sources[0]
    scaled = native.replace("outp[i] = ", "outp[i] = 0.5 * ")
    cases.append(replace(row, sources=(scaled, scaled)))
    row = _row("textureSize")
    frozen = row.sources[0].replace("u0, a1", "u0, 0")
    cases.append(replace(row, sources=(frozen, frozen)))
    *wrong, invalid, bad_size = _run(cases)
    for result in wrong:
        assert result.outcome == "wrong" and execution.DIVERGED in result.detail, result
    assert not invalid.runtime and "texture data" in invalid.unrun
    assert not bad_size.runtime and "dimensions" in bad_size.unrun


def test_wrong_face_layer_slice_or_buffer_index_cannot_pass_either_side():
    cases = []
    for name, before, after in (
        ("texture-3d", "0.5, 0.5)", "0.5, 0.75)"),
        ("texture-2d-array", "0.5, 1.0)", "0.5, 0.0)"),
        ("texture-cube", "0.5, 1.0)", "0.5, -1.0)"),
        ("texture-cube-array", "1.0, 1.0)", "1.0, 0.0)"),
        ("texel-buffer", "& 7", "& 3"),
    ):
        row = _row(name)
        native = row.sources[0]
        bad = native.replace(before, after)
        assert native != bad
        cases.append(replace(row, sources=(native, bad)))
        cases.append(replace(row, sources=(bad, bad)))
    wrong = _run(cases)
    for changed in wrong[::2]:
        assert changed.outcome == "wrong" and execution.DIVERGED in changed.detail
    for invalid in wrong[1::2]:
        assert not invalid.runtime and "texture data" in invalid.unrun
