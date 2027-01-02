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


@pytest.mark.parametrize("sign", [0, 1])
def test_only_workgroup_words_use_implicit_layout(sign):
    words = MODULE.replace("OpTypeFloat 32", f"OpTypeInt 32 {sign}")
    linked = kernel_value_helpers.implicit_tile_layout(words)
    assert linked == words.replace("OpDecorate %4 ArrayStride 4\n", "")
    assert kernel_value_helpers.implicit_tile_layout(linked) == linked


def test_passing_a_workgroup_tile_by_value_does_not_expose_a_buffer():
    calls = MODULE + "%18 = OpTypeFunction %2 %4 %6\n"
    linked = kernel_value_helpers.implicit_tile_layout(calls)
    assert linked == calls.replace("OpDecorate %4 ArrayStride 4\n", "")


@pytest.mark.parametrize(
    "assembly",
    [
        MODULE.replace("GLCompute", "MeshEXT"),
        MODULE.replace("Float 32", "Float 64"),
        MODULE.replace("Float 32", "Int 32 1").replace(
            "%4 ArrayStride 4", "%4 ArrayStride 8"
        ),
        MODULE.replace("Float 32", "Int 16 0"),
        MODULE.replace("Float 32", "Int 64 0"),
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
        "padded-signed-word",
        "half-word",
        "double-word",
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


# The fixed tile and a storage buffer share a record, including the
# layout of the nested array. The workgroup accesses fields by index.
RECORD = """OpEntryPoint GLCompute %1 "compute_main"
OpExecutionMode %1 LocalSize 2 1 1
OpDecorate %4 ArrayStride 4
OpMemberDecorate %5 0 Offset 0
OpMemberDecorate %5 1 Offset 8
OpDecorate %6 ArrayStride 12
OpDecorate %7 ArrayStride 12
%2 = OpTypeInt 32 0
%3 = OpConstant %2 2
%4 = OpTypeArray %2 %3
%5 = OpTypeStruct %4 %2
%6 = OpTypeArray %5 %3
%7 = OpTypeRuntimeArray %5
%8 = OpTypePointer StorageBuffer %7
%9 = OpTypePointer Workgroup %6
%10 = OpTypePointer Workgroup %5
%11 = OpTypePointer Workgroup %4
%12 = OpVariable %9 Workgroup
%13 = OpTypePointer StorageBuffer %5
%14 = OpTypePointer StorageBuffer %4
%15 = OpConstantNull %6
OpStore %12 %15
"""


def test_buffer_records_keep_their_members_offsets_and_strides():
    linked = kernel_value_helpers.implicit_tile_layout(RECORD)
    assert linked == (
        RECORD.replace("OpDecorate %6 ArrayStride 12\n", "")
        .replace(
            "%5 = OpTypeStruct %4 %2",
            "%workgroup_4 = OpTypeArray %2 %3\n"
            "%5 = OpTypeStruct %4 %2\n"
            "%workgroup_5 = OpTypeStruct %workgroup_4 %2",
        )
        .replace("%6 = OpTypeArray %5", "%6 = OpTypeArray %workgroup_5")
        .replace("Workgroup %5", "Workgroup %workgroup_5")
        .replace("Workgroup %4", "Workgroup %workgroup_4")
    )
    assert kernel_value_helpers.implicit_tile_layout(linked) == linked


@pytest.mark.parametrize(
    "assembly",
    [
        RECORD.replace("Offset 8", "Offset 16"),
        RECORD.replace("%6 ArrayStride 12", "%6 ArrayStride 16"),
        RECORD + "OpDecorate %5 Block\n",
        RECORD + "%workgroup_5 = OpTypeFloat 32\n",
        RECORD + "%16 = OpTypePointer StorageBuffer %6\n",
        RECORD + 'OpEntryPoint Vertex %17 "vertex"\n',
    ],
)
def test_leave_unknown_or_mixed_layouts_for_validation(assembly):
    assert kernel_value_helpers.implicit_tile_layout(assembly) == assembly


def test_multiple_compute_entries_with_fixed_sizes_share_the_layout():
    source = (
        MODULE + 'OpEntryPoint GLCompute %20 "other"\n'
        "OpExecutionMode %1 LocalSize 1 1 1\n"
        "OpExecutionMode %20 LocalSize 2 1 1\n"
    )
    linked = kernel_value_helpers.implicit_tile_layout(source)
    assert linked == source.replace("OpDecorate %4 ArrayStride 4\n", "")


@pytest.mark.parametrize(
    "typ,stride",
    [
        ("OpTypeBool", 1),
        ("OpTypeVector %2 2", 8),
        ("OpTypeVector %2 3", 16),
        ("OpTypeVector %2 4", 16),
        ("OpTypeMatrix %19 2", 16),
    ],
)
def test_only_natural_array_strides_are_removed(typ, stride):
    source = MODULE.replace(
        "%4 = OpTypeArray %2",
        f"%19 = OpTypeVector %2 2\n%20 = {typ}\n%4 = OpTypeArray %20",
    )
    decoration = f"OpDecorate %4 ArrayStride {stride}\n"
    source = source.replace("OpDecorate %4 ArrayStride 4\n", decoration)
    linked = kernel_value_helpers.implicit_tile_layout(source)
    assert linked == source.replace(decoration, "")
    padded = source.replace(decoration, f"OpDecorate %4 ArrayStride {2 * stride}\n")
    assert kernel_value_helpers.implicit_tile_layout(padded) == padded
