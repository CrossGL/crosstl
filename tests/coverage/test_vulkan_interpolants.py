"""Explicit fragment interpolation needs both a live input and observable sample positions."""

from __future__ import annotations

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import execution, lowering, probes, runner, validators
from tools.coverage import vulkan_draws as draws
from tools.coverage import vulkan_interpolants as interpolants
from tools.coverage import vulkan_projections as projections
from tools.coverage.model import PAIR, Feature, Param, Result, Signature, Type


def _glsl(mode):
    value = Type("float")
    params = [Param(value)]
    if mode == "Sample":
        params.append(Param(Type("int")))
    if mode == "Offset":
        params.append(Param(Type("float", (2,))))
    name = "interpolateAt" + mode
    return Feature(
        "glsl",
        "function",
        name,
        Signature(value, tuple(params)),
        crossgl=name,
        stage="fragment",
    )


def test_the_matrix_requires_the_right_mode_and_an_available_vulkan_profile():
    src = _glsl("Sample")
    partner = replace(src, language="spirv", name="InterpolateAtSample")
    assert projections.partners(src, partner)
    assert not projections.partners(
        src, replace(_glsl("Centroid"), language="spirv", name="InterpolateAtCentroid")
    )
    for invalid in (
        replace(src, stage="vertex"),
        replace(src, signature=_glsl("Offset").signature),
        replace(src, extension="GL_EXT_unverified"),
        replace(src, crossgl="interpolateAtCentroid"),
        replace(src, target="other"),
    ):
        assert not projections.supports(invalid)
    vector = Type("float", (2,))
    # DXC can compile the ordinary HLSL row to DXIL, but does not supply a
    # valid interpolant pointer on its ordinary Vulkan profile.
    hlsl = Feature(
        "hlsl",
        "function",
        "EvaluateAttributeAtSample",
        Signature(vector, (Param(vector), Param(Type("uint")))),
        crossgl="EvaluateAttributeAtSample",
        stage="fragment",
    )
    assert not projections.supports(hlsl)
    assert not projections.partners(src, hlsl)
    assert projections.partners(src, replace(hlsl, language="slang"))
    assert not interpolants.counterpart("glsl", "interpolateAtOffset", "slang")


def test_scalar_planes_keep_two_sample_positions_and_uncovered_centroid_pixels():
    sample = (
        draws.expected("interpolateAtSample", "glsl").view("<f4").reshape(4, 4, 4, 4)
    )
    offset = (
        draws.expected("interpolateAtOffset", "glsl").view("<f4").reshape(4, 4, 4, 4)
    )
    assert tuple(sample[0, 0, 0]) == (0.59375, 0.65625, 0.5, 1)
    assert tuple(offset[3, 0, 0]) == (0.3125, 0.8125, 0.5, 1)
    centroid = (
        draws.expected("interpolateAtCentroid", "glsl").view("<f4").reshape(4, 4, 4, 4)
    )
    assert tuple(centroid[2, 0, 0]) == (0.65625, 0.5, 0, 1)
    assert tuple(centroid[1, 0, 3]) == (1.34375, 0.5, 0, 1)
    assert (centroid[:, :, :, 0] == -51).sum() == 56
    words = centroid.view("<u4")
    moved = centroid.copy()
    moved[2, 0, 0, 0] = 0.75
    assert draws._alternate_centroid(moved.view("<u4"), words, scalar=True)
    moved[2, 0, 0, 0] = 1.125
    assert not draws._alternate_centroid(moved.view("<u4"), words, scalar=True)
    moved = centroid.copy()
    moved[0, 0, 0, 0] = 0.75
    assert not draws._alternate_centroid(moved.view("<u4"), words, scalar=True)


@pytest.mark.parametrize("sample", ["4", "-1", "0.75", "nan", "1e+20"])
def test_unsafe_or_dynamic_sample_positions_are_not_dispatched(sample):
    op = "InterpolateAtSample"
    defs = {
        "%s": ("OpConstant", ["%u", sample]),
        "%r": ("OpExtInst", ["%t", "%ext", op, "%uv", "%s"]),
    }
    with pytest.raises(interpolants.UnsafePosition):
        interpolants.check_positions(defs, op)
    defs["%s"] = ("OpLoad", ["%u", "%input"])
    with pytest.raises(interpolants.UnsafePosition):
        interpolants.check_positions(defs, op)


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_four_sample_readback_detects_wrong_centroid_offset_sample_and_reference(
    tmp_path,
):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("needs GLSL and SPIR-V tools")
    jobs = [
        (_glsl(mode), "output", "glsl") for mode in ("Centroid", "Offset", "Sample")
    ]
    rows = runner.run(jobs, workers=1, keep=tmp_path)
    assert all(r.outcome == "supported" and r.sources for r in rows)
    centroid, offset, sample = rows

    def changed(row, old, new, *, both=False):
        native, translation = row.sources
        assert old in translation
        if both:
            assert old in native
            native = native.replace(old, new)
        return replace(row, sources=(native, translation.replace(old, new)))

    mutations = [
        changed(
            centroid, "interpolateAtCentroid(uv)", "interpolateAtCentroid(uv) + 2.0"
        ),
        changed(offset, "0.25,", "0.125,"),
        changed(sample, "uv, 1)", "uv, 3)"),
        changed(sample, "uv, 1)", "uv, 4)"),
        changed(offset, "0.25,", "0.75,"),
        changed(sample, "uv, 2)", "uv, 0)", both=True),
    ]
    checked, used = execution.run([*rows, *mutations], "vulkan-lavapipe", workers=1)
    assert used == ["vulkan-lavapipe"]
    assert len(checked) == len(rows) + len(mutations)
    for row in checked[:3]:
        assert row.runtime == used[0] and row.outcome == "supported"
    for row, count in zip(checked[3:6], (8, 64, 64)):
        assert (
            row.outcome == "wrong"
            and execution.failure(row.detail) == execution.DIVERGED
        )
        assert f"{count} output words differ" in row.detail
    index, bad_offset, ref = checked[6:]
    assert not index.runtime and "sample index" in index.unrun
    assert not bad_offset.runtime and "interpolation offsets" in bad_offset.unrun
    assert not ref.runtime and "native probe" in ref.unrun


def test_bitcasts_qualify_only_for_signed_and_unsigned_sample_literals():
    op = "InterpolateAtSample"
    defs = {
        "%i": ("OpTypeInt", ["32", "1"]),
        "%u": ("OpTypeInt", ["32", "0"]),
        "%s": ("OpConstant", ["%u", "2"]),
        "%cast": ("OpBitcast", ["%i", "%s"]),
        "%r": ("OpExtInst", ["%t", "%ext", op, "%uv", "%cast"]),
        "%r2": ("OpExtInst", ["%t", "%ext", op, "%uv", "%cast"]),
    }
    assert interpolants.check_positions(defs, op)
    for source in (("OpTypeFloat", ["32"]), ("OpTypeInt", ["16", "0"])):
        with pytest.raises(interpolants.UnsafePosition):
            interpolants.check_positions({**defs, "%u": source}, op)


@pytest.mark.parametrize("mode", ["Centroid", "Sample", "Offset"])
def test_es_explicit_interpolation_is_limited_to_matching_pairs(mode):
    gl = _glsl(mode)
    es = replace(gl, language="gles")
    assert projections.partners(es, gl)
    assert projections.partners(gl, es)
    assert interpolants.source(es).startswith("#version 320 es\nprecision highp float;")
    assert not projections.supports(es)
    for direction in ("input", "output"):
        assert not draws.accepts(Result(es, direction, "supported"))
    assert not interpolants.counterpart("gles", es.name, "hlsl")
    assert bool(interpolants.counterpart("gles", es.name, "slang")) == (
        mode != "Offset"
    )
    for other in (
        replace(
            es, signature=_glsl("Sample" if mode != "Sample" else "Offset").signature
        ),
        replace(es, extension="GL_OES_shader_multisample_interpolation"),
        replace(es, stage="vertex"),
        replace(es, target="vulkan"),
    ):
        assert not projections.partners(other, gl)
        assert not projections.partners(gl, other)
    for version in ("ESSL 310", "ESSL 320", "ESSL 300", "GLSL 460", ""):
        module = f"OpCapability Shader\nOpCapability InterpolationFunction\nOpSource {version}\n"
        assert draws._supported_module(module, "", es.name, language="gles") == (
            version in {"ESSL 310", "ESSL 320"}
        )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_es_interpolation_pairs_keep_compiler_inputs_and_check_covered_samples(
    tmp_path,
):
    device = runtimes.provision(runtimes.RUNTIMES["vulkan-lavapipe"])
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("needs GLSL and SPIR-V tools")
    gl, edge = _glsl("Sample"), _glsl("Centroid")
    es = replace(gl, language="gles")
    rows = runner.run(
        [
            (es, PAIR, "glsl", gl),
            (gl, PAIR, "gles", es),
            (edge, PAIR, "gles", replace(edge, language="gles")),
        ],
        workers=1,
        keep=tmp_path,
    )
    for row in rows:
        assert row.outcome == "supported" and draws.accepts(row)
        feature = row.feature
        folder = tmp_path / f"{feature.language}-to-{row.into}" / feature.name
        original = probes.build(feature, feature.language).source
        assert (folder / "probe.frag").read_text() == original
        assert "outp[" in original
        assert all("outp[" not in side for side in row.sources)
        assert (folder / "draw-native.frag").read_text() == row.sources[0]
        assert (folder / "draw-translated.frag").read_text() == row.sources[1]

    def change_es(row, token, new):
        sides = list(row.sources)
        index = int(row.into == "gles")
        assert sides[index].startswith("#version 320 es")
        assert sides[index].count(token) == 1
        sides[index] = sides[index].replace(token, new)
        return replace(row, sources=tuple(sides))

    forward, sample, centroid = rows
    op = "interpolateAtCentroid(uv)"
    mutations = [
        change_es(sample, "uv, 1)", "uv, 3)"),
        change_es(centroid, op, op + " + 2.0"),
        change_es(sample, "uv, 1)", "uv, 4)"),
        change_es(centroid, op, op + " + 0.125"),
        change_es(forward, "uv, 1)", "uv, 3)"),
    ]
    checked, used = execution.run([*rows, *mutations], "vulkan-lavapipe", workers=1)
    assert used == ["vulkan-lavapipe"]
    for row in checked[:3]:
        assert row.runtime == used[0] and row.outcome == "supported"
    for row, count in zip(checked[3:5], (64, 8)):
        assert (
            row.outcome == "wrong"
            and execution.failure(row.detail) == execution.DIVERGED
        )
        assert f"{count} output words differ" in row.detail
    index, alternate, ref = checked[5:]
    assert not index.runtime and "sample index" in index.unrun
    assert not alternate.runtime and "centroid position" in alternate.unrun
    assert not ref.runtime and "native probe" in ref.unrun
