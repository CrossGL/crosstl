"""The WGSL output reference reads all the dimensions CrossGL stores."""

from dataclasses import replace

import pytest

from tools.coverage import execution, lowering, probes, runner, validators, wgsl_queries
from tools.coverage.features import wgsl
from tools.coverage.model import Param, Type

_TEXTURES = """
match fiu32: f32 | i32 | u32
////////////////////////////////////////////////////////////////////////////////
// Builtin Functions                                                          //
////////////////////////////////////////////////////////////////////////////////

//////////////////////////////////////////
// Textures
/////////////////////////////////////////
@must_use implicit(T: fiu32) fn textureDimensions(texture: texture_2d<T>) -> vec2<u32>
@must_use implicit(T: fiu32) fn textureNumLayers(texture: texture_2d_array<T>) -> u32
@must_use implicit(T: fiu32) fn textureNumLevels(texture: texture_2d<T>) -> u32
@must_use implicit(T: fiu32) fn textureNumSamples(texture: texture_multisampled_2d<T>) -> u32
"""
_QUERIES = {f.name: f for f in wgsl.parse(_TEXTURES)}


@pytest.mark.parametrize(
    ("name", "result", "call"),
    [
        ("textureDimensions", "vec2<i32>", "textureDimensions(u0)"),
        (
            "textureNumLayers",
            "vec3<i32>",
            "vec3<u32>(textureDimensions(u0), textureNumLayers(u0))",
        ),
        ("textureNumLevels", "i32", "textureNumLevels(u0)"),
        ("textureNumSamples", "i32", "textureNumSamples(u0)"),
    ],
)
def test_only_the_output_reference_adapts_the_native_query(name, result, call):
    feature = _QUERIES[name]
    native = probes.build(feature, "wgsl")
    source = probes.build(feature, "crossgl")
    reference = runner._output_reference(feature, "wgsl")
    assert runner._row_probe(feature, "wgsl") == native
    assert runner._row_probe(feature, "crossgl") == source
    assert native.reads != source.reads == reference.reads
    assert f"outp: array<{result}>" in reference.source
    assert f"{result}({call})" in reference.source


def test_query_reference_requires_the_exact_native_and_crossgl_overloads():
    feature = _QUERIES["textureNumLayers"]
    array = feature.counterpart.params[0]
    for changed in (
        replace(feature, language="rust"),
        replace(feature, stage="fragment"),
        replace(feature, signature=_QUERIES["textureNumLevels"].signature),
        replace(feature, crossgl="textureQueryLevels"),
        replace(
            feature,
            counterpart=replace(
                feature.counterpart, params=(array, Param(Type("int")))
            ),
        ),
        replace(
            feature, counterpart=replace(feature.counterpart, result=Type("int", (2,)))
        ),
    ):
        assert wgsl_queries.reference(changed) is None


def test_wgsl_texture_queries_detect_wrong_dimensions_layers_levels_and_samples(
    monkeypatch,
):
    if not validators.available("wgsl") or not lowering.can_lower("wgsl"):
        pytest.skip("needs naga, Tint and spirv-dis")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    rows = []
    for name, old, new in (
        ("textureDimensions", "textureDimensions(u0, 0)", "textureDimensions(u0, 1)"),
        ("textureNumLayers", "textureNumLayers(u0)", "textureDimensions(u0, 0).x"),
        ("textureNumLevels", "textureNumLevels(u0)", "(textureNumLevels(u0) + 1u)"),
        ("textureNumSamples", "textureNumSamples(u0)", "(textureNumSamples(u0) + 1u)"),
    ):
        row = runner.run_output(_QUERIES[name], "wgsl")
        assert row.outcome == "supported" and row.sources, row.detail
        native, translated = row.sources
        assert translated.count(old) == 1
        damaged = translated.replace(old, new)
        assert validators.validate("wgsl", damaged, "compute").accepted
        rows.extend([row, replace(row, sources=(native, damaged))])

    results, used = execution.run(rows, "vulkan-lavapipe", workers=1)
    if not used:
        pytest.skip("needs a Vulkan device")
    assert len(results) == 8
    for checked, wrong in zip(results[::2], results[1::2]):
        assert (
            checked.outcome == "supported" and checked.runtime == "vulkan-lavapipe"
        ), checked.unrun
        assert wrong.outcome == "wrong" and wrong.runtime == checked.runtime
        assert execution.failure(wrong.detail) == execution.DIVERGED
