"""Kernels that declare the same group memory share one declaration in targets that declare it beside them."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_groupshared_bytes import LIMIT
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

TARGETS = ["directx", "vulkan", "wgsl", "slang"]
SUMS = """
#include <metal_stdlib>
using namespace metal;
constant constexpr uint N = 4;
template <typename T>
float total(threadgroup T* a, threadgroup float* b, device const int* v) {
  for (uint j = 0; j < N; j++) { a[j] = T(v[j]) / T(2); b[j] = v[j] * v[j]; }
  float s = 0;
  for (uint j = 0; j < N; j++) s += float(a[j]) + b[j];
  return s;
}
template <typename T, typename U, typename S>
kernel void k(device const T* a [[buffer(0)]], device U* o [[buffer(1)]],
              uint i [[threadgroup_position_in_grid]]) {
  threadgroup S sums[N];
  threadgroup float squares[N];
  float all = total(sums, squares, a + i);
  o[i] = U(all + sums[1] * 100 + squares[0] * 1000);
}
#define K(NAME, T, U, S) template [[host_name(NAME)]] kernel void k<T, U, S>(device const T*, device U*, uint);
"""
KERNELS = """
K("first", int, float, float)
K("second", int, int, float)
K("third", int, float, float)
K("fourth", int, float, int)
K("fifth", int, int, int)
"""


def translated(tmp_path, source, target, **options):
    path = tmp_path / "kernels.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


def group_arrays(code):
    """The declarations of arrays in group memory in ``code``."""
    return re.findall(
        r"^(?:(?: *static )?groupshared \w+ \w+\[|var<workgroup> \w+ ?: ?array"
        r"|\s*%\w+ = OpVariable %\w+ Workgroup)",
        code,
        re.M,
    )


@pytest.mark.parametrize("target", TARGETS)
def test_kernels_share_the_arrays_that_they_declare_alike(tmp_path, target):
    code = translated(tmp_path, SUMS + KERNELS, target)
    # `sums` of float, `sums` of int and `squares`.
    assert len(group_arrays(code)) == 3, code
    if target in ("directx", "slang"):
        # The others also name the buffer of each kernel in the helper.
        helpers = set(re.findall(r"^float (total\w*)\(", code, re.M))
        assert len(helpers) == 2, code


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "sums, expected",
    [("float", [1135.0, 4211.0, 9295.0]), ("int", [1134.0, 4160.0, 9294.0])],
)
def test_values_of_a_kernel_with_shared_arrays(tmp_path, target, sums, expected):
    kinds = [sums, "float", "int"]
    kernels = [f'K("k{i}", int, float, {kind})' for i, kind in enumerate(kinds)]
    buffers = [("i", [1, 2, 3, 4, 5, 6]), ("f", [0.0] * 3)]
    values = kernel_values(tmp_path, SUMS + "\n".join(kernels), target, buffers, 3)
    assert values[1] == expected


def test_one_kernel_keeps_its_own_arrays(tmp_path):
    code = translated(tmp_path, SUMS + KERNELS, "directx", entry_point="first")
    assert len(group_arrays(code)) == 2, code


NAMES = """
#include <metal_stdlib>
using namespace metal;
float first(threadgroup float* work) { return work[0]; }
constant int size = 8;
kernel void one(device float* o [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup float work[size];
  work[0] = i + 1;
  { float work = 3; o[i] = work; }
  o[i] += first(work);
}
kernel void two(device float* o [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup float work[size];
  work[0] = 5;
  o[i] = first(work);
}
kernel void three(device float* o [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  const int size = 2;
  threadgroup float work[size];
  work[1] = 5;
  o[i] = work[1];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_other_variables_of_that_name(tmp_path, target):
    assert len(group_arrays(translated(tmp_path, NAMES, target))) == 2
    values = kernel_values(tmp_path, NAMES, target, [("f", [0.0] * 3)], 3)
    assert values[0] == [4.0, 5.0, 6.0]


def test_each_kernel_counts_the_memory_that_it_shares(tmp_path):
    """Arrays of bytes take 16 bits an element only in kernels beyond Direct3D's limit."""
    kernel = """
kernel void NAME(device uint* o [[buffer(0)]], uint i [[threadgroup_position_in_grid]]) {
  threadgroup uchar keys[SIZE]; threadgroup uint order[SIZE];
  keys[i] = uchar(i + 255); order[i] = i;
  o[i] = keys[i] + order[i];
}
"""
    kernels = "".join(
        kernel.replace("NAME", name).replace("SIZE", size)
        for name, size in [
            ("a", "4096"),
            ("b", "4096"),
            ("c", "2048"),
            ("d", "2048"),
            ("e", "5000"),
            ("f", "5000"),
        ]
    )
    source = "#include <metal_stdlib>\nusing namespace metal;\n" + kernels
    code = translated(tmp_path, source, "directx")
    declared = re.findall(r"^groupshared (\w+) \w*keys\w*\[(\d+)\]", code, re.M)
    assert 4096 * 8 == LIMIT
    expected = [("uint", "2048"), ("uint", "4096"), ("uint16_t", "5000")]
    assert sorted(declared) == expected, code


def test_kernels_that_share_all_of_the_memory_lend_it_to_the_subgroup_table(tmp_path):
    kernel = """
kernel void NAME(device float* o [[buffer(0)]], uint t [[thread_index_in_threadgroup]],
                 uint s [[simdgroup_index_in_threadgroup]]) {
  threadgroup float work[8192];
  work[t] = s;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[t] = work[t ^ 1];
}
"""
    source = "#include <metal_stdlib>\nusing namespace metal;\n"
    source += kernel.replace("NAME", "a") + kernel.replace("NAME", "b")
    code = translated(tmp_path, source, "directx")
    assert re.findall(r"^groupshared (\w+) \w+\[(\d+)\]", code, re.M) == [
        ("float", "8192")
    ]


VIEWED = """
#include <metal_stdlib>
using namespace metal;
struct alignas(8) Block { uchar bytes[8]; };
kernel void NAME(device const half* v [[buffer(0)]], device float* o [[buffer(1)]],
                 uint i [[threadgroup_position_in_grid]]) {
  threadgroup half kept[12];
  for (uint j = 0; j < 12; j += 4) *((threadgroup Block*)(kept + j)) = *((device const Block*)(v + j));
  o[i] = kept[i] * FACTOR + kept[i + 9];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_shared_arrays_that_are_read_as_another_type(tmp_path, target):
    """The array is declared as words once, with the function that writes a block of them where all kernels see it."""
    source = "".join(
        VIEWED.replace("NAME", name).replace("FACTOR", factor)
        for name, factor in [("a", "2"), ("b", "3"), ("c", "5")]
    )
    path = tmp_path / "kernels.metal"
    path.write_text(source)
    entries = crosstl.translate_entries(
        str(path),
        target,
        ["a", "b", "c"],
        format_output=False,
        narrow_buffer_layout="source",
    )
    halves = [float(k + 1) for k in range(12)]
    for name, expected in [("a", [12.0, 15.0, 18.0]), ("c", [15.0, 21.0, 27.0])]:
        if target == "directx":
            assert re.search(r"^groupshared uint \w+\[6\];", entries[name], re.M)
        buffers = [("e", halves), ("f", [0.0] * 3)]
        language = VALUE_TARGETS[target]
        values = run_code(tmp_path, language, entries[name], buffers, 3)
        assert values[1] == expected
