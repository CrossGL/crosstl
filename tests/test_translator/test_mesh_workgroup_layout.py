"""Only Naga's workgroup-only mesh output types take implicit layout on Vulkan."""

import pytest

from tests.mesh_workgroup_layout import mesh_workgroup_layout

MODULE = """OpEntryPoint MeshEXT %1 "mesh_main" %10 %11
OpMemberDecorate %2 0 Offset 0
OpMemberDecorate %3 0 Offset 16
OpDecorate %4 ArrayStride 16
OpMemberDecorate %5 0 Offset 0
OpMemberDecorate %5 1 Offset 32
OpDecorate %11 Location 0
OpDecorate %11 PerPrimitiveEXT
%2 = OpTypeStruct %16
%3 = OpTypeStruct %16
%4 = OpTypeArray %2 %7
%12 = OpTypeArray %3 %7
%13 = OpTypeInt 32 0
%5 = OpTypeStruct %4 %12 %13 %13
%6 = OpTypePointer Workgroup %5
%8 = OpTypePointer Workgroup %2
%9 = OpTypePointer Output %3
%10 = OpVariable %6 Workgroup
%11 = OpVariable %9 Output
OpSetMeshOutputsEXT %17 %18
"""


def test_only_private_workgroup_layout_changes():
    expected = MODULE
    for removed in [
        "OpMemberDecorate %2 0 Offset 0",
        "OpDecorate %4 ArrayStride 16",
        "OpMemberDecorate %5 0 Offset 0",
        "OpMemberDecorate %5 1 Offset 32",
    ]:
        expected = expected.replace(removed + "\n", "")
    assert mesh_workgroup_layout(MODULE) == expected
    assert mesh_workgroup_layout(expected) == expected


@pytest.mark.parametrize(
    "storage", ["StorageBuffer", "Uniform", "PushConstant", "Output"]
)
def test_a_shared_record_keeps_its_layout(storage):
    other = f"%20 = OpTypeStruct %5\n%21 = OpTypePointer {storage} %20\n"
    assert mesh_workgroup_layout(MODULE + other) == MODULE + other


@pytest.mark.parametrize(
    "source",
    [
        MODULE.replace("MeshEXT", "Fragment"),
        MODULE.replace("OpSetMeshOutputsEXT", "OpNop"),
        MODULE.replace("%4 %12 %13 %13", "%4 %3 %13 %13"),
        MODULE.replace("OpTypeInt 32 0", "OpTypeInt 32 1"),
        MODULE.replace("%4 %12 %13 %13", "%4 %12 %13"),
        MODULE + "OpDecorate %5 Block\n",
        MODULE + "OpDecorate %2 BufferBlock\n",
        MODULE.replace(" %10 %11", " %11"),
        MODULE + 'OpEntryPoint Fragment %99 "f"\n',
        MODULE + "%14 = OpVariable %6 Workgroup\n",
        'OpExtension "SPV_KHR_workgroup_memory_explicit_layout"\n' + MODULE,
    ],
)
def test_unknown_or_explicit_layout_stays_unchanged(source):
    assert mesh_workgroup_layout(source) == source
