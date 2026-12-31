"""Only the in-range scalar helper can add a branch to a mesh draw."""

import os
from dataclasses import replace

import pytest

from tests.conformance import runtimes
from tools.coverage import (
    execution,
    lowering,
    runner,
    validators,
    vulkan_mesh,
    vulkan_vertices,
)

from .construct_grammar import construct_feature
from .test_vulkan_mesh import _workgroup


def _wrapper():
    # Model the two calls in unoptimized DXC output. The entry calls the mesh
    # body. That body passes one copy of its selected lane to a pure helper.
    return (
        _workgroup()
        .replace(
            "%main = OpFunction",
            """%bit = OpTypeBool
%local = OpTypePointer Function %uint
%bits = OpConstant %uint 1065353216
%zero_f = OpConstant %float 0
%main = OpFunction %void None %fn
%wrapper = OpLabel
%execute = OpFunctionCall %void %draw
OpReturn
OpFunctionEnd
%draw = OpFunction""",
        )
        .replace(
            "%start = OpLabel", "%start = OpLabel\n%copy = OpVariable %local Function"
        )
        .replace(
            "%x = OpConvertUToF %float %lane",
            "OpStore %copy %lane\n%x = OpFunctionCall %float %helper %copy",
        )
        + """
%helper = OpFunction %float None %conversion
%arg = OpFunctionParameter %local
%in = OpLabel
%source = OpLoad %uint %arg
%test = OpIEqual %bit %source %zero
OpSelectionMerge %done None
OpBranchConditional %test %early %done
%early = OpLabel
OpReturnValue %zero_f
%done = OpLabel
%result = OpBitcast %float %bits
OpReturnValue %result
OpFunctionEnd
"""
    )


def _entry(shader, language="hlsl"):
    return vulkan_mesh.entry(shader, "mesh-workgroup-id", 0, language=language)


def test_finite_but_incorrect_results_remain_drawable_for_comparison():
    assert _entry(_wrapper()) == "probe"
    assert _entry(_wrapper().replace("1065353216", "0")) == "probe"
    with pytest.raises(vulkan_vertices.IndirectOutput):
        _entry(_wrapper(), "spirv")


@pytest.mark.parametrize(
    "before,after",
    [
        ("1065353216", "2139095040"),  # infinity for group one
        ("OpReturnValue %zero_f", "%bad = OpUndef %float\nOpReturnValue %bad"),
        ("%draw\nOpReturn", "%draw\nOpBranch %wrapper"),
        ("OpStore %copy %lane", "OpStore %copy %two"),
        ("%helper %copy", "%helper %arg"),
        ("OpLoad %uint %arg", "OpLoad %uint %copy"),
        ("%source = ", "OpStore %arg %two\n%source = "),
        ("%early = OpLabel", "%early = OpLabel\nOpStore %v0 %value"),
        ("%early = OpLabel", "%early = OpLabel\n%nested = OpFunctionCall %void %draw"),
        ("%test %early %done", "%test %in %done"),
        ("OpSelectionMerge", "OpLoopMerge"),
        ("OpBitcast %float %bits", "OpBitcast %uint %zero_f"),
        ("OpBitcast %float %bits", "OpBitcast %float %zero_f"),
        ("OpIEqual %bit", "OpUnknown %bit"),
        (
            "%result = OpBitcast",
            "%tmp = OpShiftLeftLogical %uint %source %bits\n%result = OpBitcast",
        ),
    ],
)
def test_unsafe_conversions_or_output_side_effects_stay_unmeasured(before, after):
    text = _wrapper()
    assert before in text
    with pytest.raises(vulkan_vertices.IndirectOutput):
        _entry(text.replace(before, after))


def test_a_third_path_cannot_hide_a_store_or_call():
    text = _wrapper().replace("%source %zero", "%source %two")
    assert _entry(text) == "probe"
    for instruction in ["OpStore %arg %one", "%call = OpFunctionCall %void %draw"]:
        with pytest.raises(vulkan_vertices.IndirectOutput):
            _entry(
                text.replace(
                    "OpReturnValue %zero_f", instruction + "\nOpReturnValue %zero_f"
                )
            )


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires a Vulkan mesh draw",
)
def test_dxc_workgroup_conversion_runs_its_original_paths():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("hlsl") or not validators.available("spirv"):
        pytest.skip("requires DXC and SPIR-V validation")

    row = runner.run_output(construct_feature("hlsl", "mesh-workgroup-id"), "hlsl")
    assert row.outcome == "supported" and row.sources
    source, translated = row.sources
    zero = "return 0.0f;"
    assert translated.count(zero) == 1
    jobs = [
        (source, translated.replace(zero, "return 1.0f;")),
        (source, translated.replace("group.x", "group.y")),
        (
            source.replace("group.x", "group.y"),
            translated.replace("group.x", "group.y"),
        ),
        (source, translated.replace(zero, "return asfloat(0x7fc00000u);")),
    ]
    results, devices = execution.run(
        [row, *(replace(row, sources=pair) for pair in jobs)], runtime.id, workers=1
    )
    good, bad_zero, bad_axis, bad_source, nonfinite = results
    assert devices == [runtime.id]
    assert good.outcome == "supported" and good.runtime == runtime.id
    for wrong in (bad_zero, bad_axis):
        assert (
            wrong.outcome == "wrong"
            and execution.failure(wrong.detail) == execution.DIVERGED
        )
    assert not bad_source.runtime and "native probe diverged" in bad_source.unrun
    assert not nonfinite.runtime and "unavailable" in nonfinite.unrun
