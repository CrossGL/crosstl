"""Prove the exact index and control flow of all three local mesh writes."""

import pytest

from tests.conformance.interface import InterfaceChanged
from tools.coverage import vulkan_mesh, vulkan_mesh_conversion, vulkan_vertices

from .test_vulkan_mesh import _geometry


def _local():
    return (
        _geometry()
        .split("%main = OpFunction")[0]
        .replace("%indices\n", "%indices %local\n", 1)
        .replace("LocalSize 1", "LocalSize 3")
        .replace("%tri %one %one %one", "%tri %three %one %one")
        + """OpDecorate %local BuiltIn LocalInvocationIndex
%bool = OpTypeBool
%input = OpTypePointer Input %uint
%local = OpVariable %input Input
%z = OpConstant %float 0
%main = OpFunction %void None %fn
%start = OpLabel
OpSetMeshOutputsEXT %three %one
%lane = OpLoad %uint %local
%x = OpConvertUToF %float %lane
%position = OpCompositeConstruct %vec %x %z %z %f
%inRange = OpULessThan %bool %lane %three
OpSelectionMerge %next None
OpBranchConditional %inRange %valid %exit
%valid = OpLabel
OpBranch %next
%exit = OpLabel
OpReturn
%next = OpLabel
%id = OpIAdd %uint %zero %lane
%vertex = OpInBoundsAccessChain %out %vertices %id
OpStore %vertex %position
%first = OpIEqual %bool %lane %zero
OpSelectionMerge %end None
OpBranchConditional %first %write %end
%write = OpLabel
%idx = OpAccessChain %ord %indices %zero
OpStore %idx %order
OpBranch %end
%end = OpLabel
OpReturn
OpFunctionEnd"""
    )


@pytest.mark.parametrize(
    "before,after",
    [
        ("LocalSize 3", "LocalSize 1"),
        ("%tri %three %one %one", "%tri %one %one %one"),
        ("OutputsEXT %three", "OutputsEXT %two"),
        ("%lane %three", "%lane %two"),
        ("%inRange %valid %exit", "%inRange %exit %valid"),
        ("%valid = OpLabel\nOpBranch %next", "%valid = OpLabel\nOpBranch %start"),
        ("OpIAdd %uint %zero", "OpIAdd %uint %one"),
        ("%vertices %id", "%vertices %zero"),
        (
            "OpStore %vertex %position",
            "OpStore %vertex %position\nOpStore %vertex %position",
        ),
        ("%lane %zero", "%lane %one"),
        ("%first %write %end", "%first %end %write"),
        ("%indices %zero", "%indices %lane"),
        ("OpStore %idx %order", ""),
        ("OpBranch %end", "OpBranch %write"),
        ("OpReturn\n%next", "OpStore %idx %order\nOpReturn\n%next"),
        ("OpStore %vertex", "OpControlBarrier %one %one %one\nOpStore %vertex"),
        ("OpConvertUToF %float %lane", "OpFunctionCall %float %unknown %lane"),
    ],
)
def test_reject_shared_incomplete_and_unproven_mesh_writes(before, after):
    original = _local()
    assert vulkan_mesh.entry(original, vulkan_mesh.LOCAL, 0) == "probe"
    assert original.count(before) == 1
    with pytest.raises(vulkan_vertices.IndirectOutput):
        vulkan_mesh.entry(original.replace(before, after), vulkan_mesh.LOCAL, 0)


def test_lane_identity_is_distinct_from_the_group_or_a_vertex_component():
    for builtin in ("WorkgroupId", "LocalInvocationId"):
        with pytest.raises(InterfaceChanged, match="LocalInvocationIndex"):
            vulkan_mesh.entry(
                _local().replace("LocalInvocationIndex", builtin), vulkan_mesh.LOCAL, 0
            )
    with pytest.raises(vulkan_vertices.IndirectOutput, match="two bounded"):
        vulkan_mesh.entry(_local(), vulkan_mesh.LOCAL, 0, visible=True)


def test_local_conversion_must_also_preserve_index_two():
    # A scalar helper mapping index two to zero preserves the first two
    # input values. The invisible mesh draw cannot distinguish it by itself.
    declarations = {
        "%param": ("OpTypePointer", ["Function", "%u"]),
        "%u": ("OpTypeInt", ["32", "0"]),
        "%f": ("OpTypeFloat", ["32"]),
        "%one": ("OpConstant", ["%u", "1"]),
        "%zero": ("OpConstant", ["%f", "0"]),
        "%unit": ("OpConstant", ["%f", "1"]),
    }
    body = """%input = OpFunctionParameter %param
%head = OpLabel
%index = OpLoad %u %input
%test = OpIEqual %bool %index %one
OpSelectionMerge %done None
OpBranchConditional %test %then %done
%then = OpLabel
OpReturnValue %unit
%done = OpLabel
OpReturnValue %zero"""
    vulkan_mesh_conversion.check(body, declarations)
    with pytest.raises(
        vulkan_vertices.IndirectOutput, match="Incorrect mesh invocation"
    ):
        vulkan_mesh_conversion.check(body, declarations, local=True)
