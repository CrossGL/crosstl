"""Exercise the three observable triangle-domain evaluation probes."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    rustgpu,
    validators,
    vulkan_draws,
)
from tools.coverage import vulkan_tessellation as evaluation
from tools.coverage import vulkan_vertices
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature


@pytest.mark.parametrize(
    "language,name",
    [
        (lang, name)
        for lang in ("glsl", "hlsl", "rust", "slang", "spirv")
        for name in evaluation.PROBES
        if not (name == "tessellation-winding-cw" and lang in ("hlsl", "slang"))
    ],
)
def test_only_evaluation_templates_with_known_patch_layouts(language, name):
    feature = construct_feature(language, name)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row)
    assert execution.executable(replace(row, direction="output"))
    assert feature.target == (rustgpu.EVALUATION_CORE if language == "rust" else "")
    for change in (
        dict(stage="tessellation-control"),
        dict(category="compute"),
        dict(target="vulkan"),
        dict(language="wgsl"),
        dict(name="tessellation-domain-quads"),
        dict(name="tessellation-domain-isolines"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    partner = "rust" if language != "rust" else "spirv"
    profile = rustgpu.EVALUATION_CORE if partner == "rust" else ""
    pair = replace(row, direction=PAIR, into=partner, partner_target=profile)
    assert vulkan_draws.accepts(pair)
    assert not vulkan_draws.accepts(replace(pair, partner_target=rustgpu.GEOMETRY_CORE))
    if name == "tessellation-winding-cw":
        for target in ("hlsl", "slang"):
            assert not vulkan_draws.accepts(
                replace(pair, into=target, partner_target="")
            )


_MODULE = """OpCapability Tessellation
OpEntryPoint TessellationEvaluation %entry "evaluate" %corners %coord %outer %inner %position
OpExecutionMode %entry Triangles
OpExecutionMode %entry VertexOrderCcw
OpExecutionMode %entry SpacingEqual
OpDecorate %corners Location 0
OpDecorate %coord BuiltIn TessCoord
OpDecorate %outer Patch
OpDecorate %outer BuiltIn TessLevelOuter
OpDecorate %inner Patch
OpDecorate %inner BuiltIn TessLevelInner
OpDecorate %position BuiltIn Position
%float = OpTypeFloat 32
%vec4 = OpTypeVector %float 4
%vec3 = OpTypeVector %float 3
%int = OpTypeInt 32 0
%size = OpConstant %int 32
%two = OpConstant %int 2
%four = OpConstant %int 4
%points = OpTypeArray %vec4 %size
%edges = OpTypeArray %float %four
%inside = OpTypeArray %float %two
%a = OpTypePointer Input %points
%b = OpTypePointer Input %vec3
%c = OpTypePointer Input %edges
%d = OpTypePointer Input %inside
%e = OpTypePointer Output %vec4
%f = OpTypePointer Input %vec4
%corners = OpVariable %a Input
%coord = OpVariable %b Input
%outer = OpVariable %c Input
%inner = OpVariable %d Input
%position = OpVariable %e Output
%entry = OpFunction %void None %signature
%body = OpLabel
%ptr = OpAccessChain %f %corners %two
%value = OpLoad %vec4 %ptr
OpStore %position %value
OpReturn
OpFunctionEnd
"""
_NAME = "tessellation-level-input"


@pytest.mark.parametrize(
    "before, after",
    [
        ("TessellationEvaluation", "TessellationControl"),
        ("Triangles", "Quads"),
        ("SpacingEqual", "SpacingFractionalOdd"),
        ("VertexOrderCcw", "VertexOrderCw"),
        ("Location 0", "Location 1"),
        ("BuiltIn Position", "BuiltIn PointSize"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpConstant %int 32", "OpConstant %int 2"),
        ("OpTypeVector %float 3", "OpTypeVector %float 2"),
        ("OpDecorate %outer Patch", ""),
        ("OpDecorate %inner Patch", "OpDecorate %coord Patch"),
        ("OpDecorate %inner Patch", "OpDecorate %inner Patch\nOpDecorate %inner Patch"),
        ("OpTypeArray %float %four", "OpTypeArray %float %two"),
        ("BuiltIn TessLevelInner", "BuiltIn TessLevelOuter"),
        ("OpStore %position %value", ""),
    ],
)
def test_patch_decorations_input_widths_and_triangle_modes_are_required(before, after):
    assert evaluation.entry(_MODULE, _NAME, "glsl") == ("evaluate", 0)
    with pytest.raises(InterfaceChanged):
        evaluation.entry(_MODULE.replace(before, after), _NAME, "glsl")


@pytest.mark.parametrize(
    "change",
    [
        "OpLoad %points %corners",
        "OpAccessChain %f %corners %four",
        "OpAccessChain %f %corners %value",
        "OpCopyObject %a %corners",
    ],
)
def test_never_submit_unproven_control_point_reads(change):
    with pytest.raises(vulkan_vertices.IndirectOutput):
        evaluation.entry(
            _MODULE.replace("OpAccessChain %f %corners %two", change), _NAME, "glsl"
        )


def test_a_retained_hull_stage_does_not_replace_the_selected_entry():
    control = """OpEntryPoint TessellationControl %hull "control" %in
OpExecutionMode %hull OutputVertices 3
OpDecorate %in Location 0
%in = OpVariable %a Input
"""
    assert evaluation.entry(control + _MODULE, _NAME, "spirv") == ("evaluate", 0)
    with pytest.raises(vulkan_vertices.IndirectOutput):
        evaluation.entry(control.replace("%in", "%corners") + _MODULE, _NAME, "spirv")
    with pytest.raises(InterfaceChanged):
        evaluation.entry(
            control + _MODULE.replace("Triangles", "Isolines"), _NAME, "spirv"
        )


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize(
    "source",
    [
        "float4 corner: POSITION1;",
        'float4 corner: POSITION; [partitioning("fractional_even")]',
        'float4 corner: POSITION; [outputtopology("triangle_cw")]',
    ],
)
def test_directx_cannot_renumber_the_only_input_or_override_the_hull(
    tmp_path, language, source
):
    module, result = vulkan_draws._module(
        tmp_path, language, source, _NAME, 0, "", language
    )
    assert module is None and result["outcome"] == "interface-changed"


def test_another_first_corner_cannot_pass_or_hide_wrong_winding(tmp_path):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    name = "tessellation-evaluation"
    expected = vulkan_draws.expected(name).reshape(4, 4, 4)
    record = dict(runtime=runtime.id, status="executed", device=runtime.expect)

    def read(image):
        (tmp_path / "pixels.bin").write_bytes(image.tobytes())
        outputs = {}
        result = vulkan_draws._readback(
            tmp_path / "job", record, "00-native", outputs, name, runtime
        )
        return result["outcome"], outputs

    rotated = expected[:, [1, 2, 0, 3]]
    assert read(rotated) == ("unavailable", {})
    reversed_order = expected[:, [0, 2, 1, 3]]
    assert read(reversed_order)[0] == "diverged"
    rotated[0, 3, 0] ^= np.uint32(1)
    assert read(rotated)[0] == "diverged"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
@pytest.mark.parametrize(
    "name, before, after",
    [
        ("tessellation-evaluation", "[2] *", "[0] *"),
        ("tessellation-level-input", "gl_TessLevelOuter[0]", "gl_TessLevelOuter[1]"),
        ("tessellation-winding-cw", "[2] *", "[1] *"),
    ],
)
def test_compare_positions_before_clipping(name, before, after):
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", name), "glsl")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources
    assert before in source and before in translated
    bad = translated.replace(before, after)
    order = "cw" if name == "tessellation-winding-cw" else "ccw"
    reversed_order = "ccw" if order == "cw" else "cw"
    controls = [
        (source, bad),
        (source.replace(before, after), bad),
        (source, translated.replace("spacing, " + order, "spacing, " + reversed_order)),
        (source.replace("location = 0", "location = 1"), translated),
        (source, translated.replace("[2] *", "[3] *")),
    ]
    checked, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in controls)], runtime.id, workers=1
    )
    assert devices == [runtime.id]
    good, wrong, both, rebound, untrusted, unsafe = checked
    assert good.outcome == "supported" and good.runtime == runtime.id
    assert (
        wrong.outcome == "wrong"
        and execution.failure(wrong.detail) == execution.DIVERGED
    )
    assert not both.runtime and "native probe diverged" in both.unrun
    assert (
        rebound.outcome == "wrong"
        and execution.failure(rebound.detail) == execution.REBOUND
    )
    assert not untrusted.runtime and "interface-changed" in untrusted.unrun
    assert not unsafe.runtime and "supplied corners" in unsafe.unrun
