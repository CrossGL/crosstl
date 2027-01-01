"""Workgroup memory and host buffer layouts in Naga's compute modules."""

import pytest

from tests import kernel_value_helpers

# The local copy and tile use the same array type. The last two arrays are
# visible to host buffers, one via the element type of a runtime array.
MODULE = """OpEntryPoint GLCompute %1 "compute_main"
OpDecorate %4 ArrayStride 4
OpDecorate %6 ArrayStride 4
OpDecorate %9 ArrayStride 4
OpDecorate %10 ArrayStride 32
%2 = OpTypeFloat 32
%4 = OpTypeArray %2 %3
%5 = OpTypePointer Function %4
%6 = OpTypeArray %2 %3
%7 = OpTypePointer Workgroup %4
%8 = OpTypePointer StorageBuffer %6
%9 = OpTypeArray %2 %3
%10 = OpTypeRuntimeArray %9
%11 = OpTypePointer Workgroup %9
%12 = OpTypePointer StorageBuffer %10
%13 = OpVariable %7 Workgroup
%14 = OpVariable %11 Workgroup
"""


def test_only_the_local_float_tile_uses_implicit_layout():
    linked = kernel_value_helpers.implicit_tile_layout(MODULE)
    assert linked == MODULE.replace("OpDecorate %4 ArrayStride 4\n", "")
    assert kernel_value_helpers.implicit_tile_layout(linked) == linked


@pytest.mark.parametrize(
    "assembly",
    [
        MODULE.replace("GLCompute", "MeshEXT"),
        MODULE.replace("Float 32", "Float 64"),
        MODULE.replace("%4 ArrayStride 4", "%4 ArrayStride 8"),
        MODULE.replace("OpVariable %7 Workgroup", "OpVariable %5 Function"),
        MODULE + "%15 = OpTypeStruct %4\n",
        MODULE + "%15 = OpTypePointer Uniform %4\n",
        MODULE + "%15 = OpTypePointer StorageBuffer %4\n",
        'OpExtension "SPV_KHR_workgroup_memory_explicit_layout"\n' + MODULE,
        MODULE + 'OpEntryPoint GLCompute %19 "other"\n',
        MODULE + "%15 = OpTypeArray %4 %3\n",
    ],
    ids=(
        "mesh",
        "double",
        "padded",
        "no-tile",
        "member",
        "uniform",
        "storage",
        "explicit",
        "multi-entry",
        "array-of-tiles",
    ),
)
def test_other_types_and_interfaces_keep_their_layout(assembly):
    assert kernel_value_helpers.implicit_tile_layout(assembly) == assembly
