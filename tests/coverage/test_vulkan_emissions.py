"""Direct geometry calls need a fresh position for each point and each line endpoint."""

import os
from dataclasses import replace

import pytest

from tools.coverage import execution, runner, vulkan_draws
from tools.coverage.model import PAIR, VOID, Feature, Param, Result, Signature, Type

_CALLS = ("EmitVertex", "EmitStreamVertex", "EndPrimitive", "EndStreamPrimitive")


def _feature(language, operation):
    spirv = language == "spirv"
    params = (Param(Type("int"), "const"),) if "Stream" in operation else ()
    return Feature(
        language,
        "function",
        ("Op" if spirv else "") + operation,
        Signature(VOID, params),
        group="core-primitive" if spirv else "geometry-shader-functions",
        crossgl=operation,
        stage="geometry",
        spelling=operation if spirv else "",
    )


@pytest.mark.parametrize("language", ("glsl", "spirv"))
@pytest.mark.parametrize("operation", _CALLS)
def test_only_the_direct_geometry_function_enters_the_draw(language, operation):
    feature = _feature(language, operation)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert not execution.executable(row)
    for missing in (("one",), ("", "target"), ("native", "")):
        assert not execution.executable(replace(row, companion_sources=missing))
    row = replace(row, companion_sources=("source draw", "target draw"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert not vulkan_draws.accepts(
        replace(row, direction=PAIR, into="spirv" if language == "glsl" else "glsl")
    )
    for change in (
        dict(category="graphics"),
        dict(language="hlsl"),
        dict(stage="compute"),
        dict(group=""),
        dict(signature=None),
        dict(crossgl="different"),
        dict(spelling="other"),
        dict(target="hlsl"),
        dict(extension="unexpected"),
        dict(counterpart=Signature(VOID, ())),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        ), change


_VERTEX = """OpStore %3 %v
OpEmitStreamVertex %zero
"""

_SEGMENTS = (
    """OpCapability Geometry
OpCapability GeometryStreams
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %1 "draw" %2 %3
OpExecutionMode %1 InputPoints
OpExecutionMode %1 OutputLineStrip
OpExecutionMode %1 Invocations 1
OpExecutionMode %1 OutputVertices 4
OpDecorate %2 Location 0
OpDecorate %3 Stream 0
OpDecorate %3 BuiltIn Position
%void = OpTypeVoid
%fn = OpTypeFunction %void
%int = OpTypeInt 32 1
%zero = OpConstant %int 0
%one = OpConstant %int 1
%float = OpTypeFloat 32
%vec = OpTypeVector %float 4
%a = OpTypeArray %vec %one
%in = OpTypePointer Input %a
%element = OpTypePointer Input %vec
%out = OpTypePointer Output %vec
%2 = OpVariable %in Input
%3 = OpVariable %out Output
%1 = OpFunction %void None %fn
%label = OpLabel
%ptr = OpAccessChain %element %2 %zero
%v = OpLoad %vec %ptr
"""
    + _VERTEX * 2
    + "OpEndStreamPrimitive %zero\n"
    + _VERTEX * 2
    + "OpReturn\nOpFunctionEnd\n"
)


@pytest.mark.parametrize(
    "before, after",
    [
        ("OutputLineStrip", "OutputPoints"),
        ("OutputVertices 4", "OutputVertices 5"),
        ("OpDecorate %3 Stream 0", ""),
        ("OpDecorate %3 Stream 0", "OpDecorate %3 Stream 1"),
        ("OpStore %3 %v", ""),
        ("OpEmitStreamVertex %zero", ""),
        ("OpEmitStreamVertex %zero", "OpEmitVertex"),
        ("OpEmitStreamVertex %zero", "OpEmitStreamVertex %one"),
        ("OpEndStreamPrimitive %zero", ""),
        ("OpEndStreamPrimitive %zero", "OpEndPrimitive"),
        ("OpEndStreamPrimitive %zero", "OpEndStreamPrimitive %one"),
        (
            _VERTEX + "OpEndStreamPrimitive %zero\n",
            "OpEndStreamPrimitive %zero\n" + _VERTEX,
        ),
        ("OpLoad %vec %ptr", "OpUndef %vec"),
    ],
)
def test_the_cut_must_follow_two_complete_vertices_on_stream_zero(before, after):
    from tests.conformance.interface import InterfaceChanged
    from tools.coverage import vulkan_geometry, vulkan_vertices

    name = "OpEndStreamPrimitive"
    assert vulkan_geometry.interface(_SEGMENTS, name, "spirv") == (
        "draw",
        ("%1", "%3", ""),
    )
    assert before in _SEGMENTS
    with pytest.raises((InterfaceChanged, vulkan_vertices.IndirectOutput)):
        vulkan_geometry.interface(_SEGMENTS.replace(before, after, 1), name, "spirv")


def test_unavailable_emission_draw_keeps_the_original_link_inputs(monkeypatch):
    from tools.coverage import linking

    def missing(row, *args):
        return replace(row, unrun="missing compiler")

    monkeypatch.setattr(runner, "_draw_sources", missing)
    feature = _feature("glsl", "EmitVertex")
    row = runner._graphics_sources(
        Result(feature, "output", "supported"), "reference", "output"
    )
    assert row.sources == ("reference", "output") and linking.linkable(row)
    assert not execution.executable(row)
    assert row.unrun == "missing compiler"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_each_call_writes_both_its_own_pixels_and_feedback():
    from tests.conformance import runtimes
    from tools.coverage import lowering, validators

    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not (lowering.can_lower("glsl") and validators.available("spirv")):
        pytest.skip("requires glslang and spirv-tools")
    rows = [
        build(_feature(language, call), language)
        for call in _CALLS
        for language in ("glsl", "spirv")
        for build in (runner.run_input, runner.run_output)
    ]
    for row in rows:
        assert row.sources and row.companion_sources, row.detail or row.unrun
        if row.feature.language == "glsl":
            assert all(
                "outp" in program and "gl_Position" not in program
                for program in row.sources
            )
            assert all("gl_Position" in program for program in row.companion_sources)
    checked, devices = execution.run(rows, runtime.id, workers=1)
    assert runtime.id in devices and len(checked) == 16
    for row in checked:
        assert row.outcome == "supported" and row.runtime == runtime.id, (
            row.feature.name,
            row.direction,
            row.unrun,
            row.detail,
        )

    # These points still cover the same pixels. Only the raw clip positions change.
    points = next(row for row in rows if row.feature.name == "EmitVertex")
    source, translated = points.companion_sources
    native = source.replace("vec4(0.25,", "vec4(0.375,")
    shifted = translated.replace("vec4(0.25,", "vec4(0.375,")
    depth = translated.replace("0.75, 0.0, 0.25", "0.75, 0.0, 0.125")
    assert source != native and shifted != translated != depth
    lines = next(row for row in rows if row.feature.name == "EndStreamPrimitive")
    reference, segments = lines.companion_sources
    joined = segments.replace("EndStreamPrimitive(0);", "")
    assert joined != segments
    moved, changed, bad_reference, both, cut, missing = execution.run(
        [
            replace(points, companion_sources=(source, shifted)),
            replace(points, companion_sources=(source, depth)),
            replace(points, companion_sources=(native, translated)),
            replace(points, companion_sources=(native, shifted)),
            replace(lines, companion_sources=(reference, joined)),
            replace(checked[0], companion_sources=()),
        ],
        runtime.id,
        workers=1,
    )[0]
    for result, words in ((moved, 4), (changed, 8)):
        assert result.runtime == runtime.id and result.outcome == "wrong", result.unrun
        assert f"{words} output words differ" in result.detail
    for result in (bad_reference, both):
        assert not result.runtime and "geometry feedback position" in result.unrun
    assert cut.outcome == "wrong" and "vertex or cut order" in cut.detail
    assert not missing.runtime and missing.unrun
