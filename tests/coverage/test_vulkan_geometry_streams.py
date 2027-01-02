"""A point from stream zero does not prove a write to stream one."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    validators,
    vulkan_draws,
    vulkan_geometry,
    vulkan_vertices,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

_NAME = "geometry-streams"


@pytest.mark.parametrize("language", ["glsl", "spirv", "hlsl", "slang"])
def test_only_backends_with_distinct_vulkan_streams_are_selected(language):
    feature = construct_feature(language, _NAME)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    native = language in ("glsl", "spirv")
    assert execution.executable(row) == native
    assert execution.executable(replace(row, direction="output")) == native
    assert vulkan_geometry.TOPOLOGIES[_NAME] == "points"
    for change in (
        dict(stage="fragment"),
        dict(category="compute"),
        dict(target="vulkan"),
        dict(language="wgsl"),
        dict(language="rust"),
        dict(group=""),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for target in ("glsl", "spirv", "slang", "hlsl"):
        pair = replace(row, direction=PAIR, into=target)
        assert vulkan_draws.accepts(pair) == ({language, target} == {"glsl", "spirv"})


_STREAMS = """OpCapability Geometry
OpCapability GeometryStreams
OpMemoryModel Logical GLSL450
OpEntryPoint Geometry %1 "draw" %2 %3 %4
OpExecutionMode %1 InputPoints
OpExecutionMode %1 OutputPoints
OpExecutionMode %1 Invocations 1
OpExecutionMode %1 OutputVertices 2
OpDecorate %2 Location 0
OpDecorate %3 Stream 0
OpDecorate %3 BuiltIn Position
OpDecorate %4 Stream 1
OpDecorate %4 Location 0
%void = OpTypeVoid
%fn = OpTypeFunction %void
%int = OpTypeInt 32 1
%zero = OpConstant %int 0
%one = OpConstant %int 1
%float = OpTypeFloat 32
%vec = OpTypeVector %float 4
%two = OpConstant %float 2
%a = OpTypeArray %vec %one
%in = OpTypePointer Input %a
%element = OpTypePointer Input %vec
%out = OpTypePointer Output %vec
%2 = OpVariable %in Input
%3 = OpVariable %out Output
%4 = OpVariable %out Output
%1 = OpFunction %void None %fn
%label = OpLabel
%ptr = OpAccessChain %element %2 %zero
%v = OpLoad %vec %ptr
OpStore %3 %v
OpEmitStreamVertex %zero
OpEndStreamPrimitive %zero
%doubled = OpVectorTimesScalar %vec %v %two
OpStore %4 %doubled
OpEmitStreamVertex %one
OpEndStreamPrimitive %one
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "before, after",
    [
        ("Invocations 1", "Invocations 2"),
        ("OutputVertices 2", "OutputVertices 1"),
        ("OpDecorate %4 Stream 1", "OpDecorate %4 Stream 0"),
        ("OpDecorate %3 Stream 0", ""),
        ("OpDecorate %4 Location 0", "OpDecorate %4 Location 1"),
        ("OpDecorate %4 Stream 1", "OpDecorate %4 Stream 1\nOpDecorate %4 Stream 1"),
        ("OpAccessChain %element %2 %zero", "OpAccessChain %element %2 %one"),
        ("OpStore %4 %doubled", ""),
        ("OpStore %3 %v", "OpStore %4 %v"),
        ("OpEmitStreamVertex %zero", "OpEmitVertex"),
        ("OpEmitStreamVertex %one", "OpEmitStreamVertex %zero"),
        ("OpEndStreamPrimitive %zero", ""),
        ("OpEndStreamPrimitive %one", "OpEndStreamPrimitive %zero"),
        ("OpEndStreamPrimitive %one", ""),
        ("OpVectorTimesScalar %vec %v %two", "OpUndef %vec"),
    ],
)
def test_stream_ids_and_cuts_are_required_even_for_points(before, after):
    assert vulkan_geometry.interface(_STREAMS, _NAME, "spirv") == (
        "draw",
        ("%1", "%3", "", "%4"),
    )
    assert before in _STREAMS
    with pytest.raises((InterfaceChanged, vulkan_vertices.IndirectOutput)):
        vulkan_geometry.interface(_STREAMS.replace(before, after), _NAME, "spirv")


def test_reordering_complete_primitives_is_invisible_to_the_two_capture_buffers():
    head, a = _STREAMS.split("OpStore %3")
    first, b = a.split("%doubled =")
    second, tail = b.split("OpReturn")
    reversed_order = (
        head + "%doubled =" + second + "OpStore %3" + first + "OpReturn" + tail
    )
    with pytest.raises(InterfaceChanged, match="stream zero then one"):
        vulkan_geometry.interface(reversed_order, _NAME, "spirv")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="requires Vulkan"
)
def test_bad_extra_stream_is_measured_separately_from_the_original_color():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not (lowering.can_lower("glsl") and validators.available("spirv")):
        pytest.skip("requires glslang and spirv-tools")
    row = runner.run_input(construct_feature("glsl", _NAME), "glsl")
    assert row.sources and not row.companion_sources, row.detail or row.unrun
    source, target = row.sources
    first = target.replace(
        "gl_Position = position[0];", "gl_Position = position[0] * 4.0;"
    )
    second = target.replace(" * 2.0", " * 4.0")
    native = source.replace(" * 2.0", " * 4.0")
    assert first != second != target != first and native != source
    good, position, extra, reference = execution.run(
        [
            row,
            replace(row, sources=(source, first)),
            replace(row, sources=(source, second)),
            replace(row, sources=(native, target)),
        ],
        runtime.id,
        workers=1,
    )[0]
    assert good.runtime == runtime.id and good.outcome == "supported", good.unrun
    for result in position, extra:
        assert result.runtime == runtime.id and result.outcome == "wrong", result.unrun
        assert "computes different results" in result.detail
    assert "16 output words differ" in extra.detail
    assert not reference.runtime and "stream 1" in reference.unrun
