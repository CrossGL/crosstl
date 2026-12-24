"""Atomic functions of CUDA, HIP, OpenCL C and Metal take a pointer; CrossGL's name the element it points at.

``atomicAdd(hist + bin, 1)`` and ``atomic_inc(counter)`` were imported with the pointer itself as the target. Slang and
GLSL output wrote it as it was, which their compilers reject, and the other targets refused it.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

C_TARGETS = [
    ("&p[i]", "p[i]"),
    ("p", "p[0]"),
    ("p + i", "p[i]"),
    ("1 + p", "p[1]"),
    ("i + p", "p[i]"),
    ("p + i + 1", "p[(i + 1)]"),
    ("p + i - 1", "p[(i - 1)]"),
    ("&p[i] + 2", "p[(i + 2)]"),
    ("local", "local[0]"),
    ("grid[1] + i", "grid[1][i]"),
    ("s->counts + i", "s->counts[i]"),
    ("&s->count", "s->count"),
]

CUDA = """
struct S {{ int count; int counts[4]; }};
__global__ void k(int *p, S *s) {{
    __shared__ int local[4];
    __shared__ int grid[2][4];
    int i = blockIdx.x;
    atomicAdd({0}, 1);
}}
"""

OPENCL = """
typedef struct {{ int count; int counts[4]; }} S;
__kernel void k(volatile __global int *p, __global S *s) {{
    __local int local_[4];
    __local int grid[2][4];
    int i = get_global_id(0);
    atomic_add({0}, 1);
}}
"""


def translate(tmp_path, source, extension, target="cgl"):
    path = tmp_path / f"kernel.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def atomic_target(crossgl):
    """The first argument of the program's one ``atomicAdd`` call."""
    return re.search(r"atomicAdd\((.*), 1\)", crossgl).group(1)


@pytest.mark.parametrize(("pointer", "element"), C_TARGETS)
@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_cuda_and_hip_atomics_name_the_element(tmp_path, extension, pointer, element):
    crossgl = translate(tmp_path, CUDA.format(pointer), extension)
    assert atomic_target(crossgl) == element


@pytest.mark.parametrize(("pointer", "element"), C_TARGETS)
def test_opencl_atomics_name_the_element(tmp_path, pointer, element):
    pointer, element = (
        re.sub(r"\blocal\b", "local_", text) for text in (pointer, element)
    )
    crossgl = translate(tmp_path, OPENCL.format(pointer), "cl")
    assert atomic_target(crossgl) == element


@pytest.mark.parametrize(
    ("extension", "source"),
    [
        (
            "cu",
            "__global__ void k(volatile int *p, unsigned int *q)"
            " {{ atomicAdd((int *)p + 1, 1); }}",
        ),
        (
            "hip",
            "__global__ void k(volatile int *p, unsigned int *q)"
            " {{ atomicAdd((int *)p + 1, 1); }}",
        ),
        (
            "cl",
            "__kernel void k(__global int *p)"
            " {{ atomic_add((volatile __global int *)p + 1, 1); }}",
        ),
    ],
)
def test_a_cast_that_only_changes_qualifiers_is_dropped(tmp_path, extension, source):
    assert atomic_target(translate(tmp_path, source.format(), extension)) == "p[1]"


def test_a_cast_to_another_type_keeps_its_type(tmp_path):
    source = "__global__ void k(unsigned int *p) { atomicAdd((int *)p, 1); }"
    assert atomic_target(translate(tmp_path, source, "cu")) == "ptr<i32>(p)[0]"


@pytest.mark.parametrize(
    ("pointer", "element"),
    [
        ("p", "p[0]"),
        ("p + i", "p[i]"),
        ("1 + p", "p[1]"),
        ("local", "local[0]"),
        ("&s[i].count", "s[i].count"),
        ("s[i].counts + 1", "s[i].counts[1]"),
        ("&s->count", "s[0].count"),
        ("(device atomic_int *)plain + i", "plain[i]"),
    ],
)
def test_metal_atomics_change_the_buffer_and_not_a_copy(tmp_path, pointer, element):
    crossgl = translate(
        tmp_path,
        f"""
        #include <metal_stdlib>
        using namespace metal;
        struct S {{ atomic_int count; atomic_int counts[4]; }};
        kernel void k(device atomic_int *p [[buffer(0)]], device S *s [[buffer(1)]],
                      device int *plain [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
            threadgroup atomic_int local[4];
            atomic_fetch_add_explicit({pointer}, 1, memory_order_relaxed);
        }}
        """,
        "metal",
    )
    assert atomic_target(crossgl) == element


HISTOGRAM = {
    "cu": (
        """
struct Totals { int count; int bins[4]; };
__global__ void k(int *value, int *counter, unsigned int *hist, Totals *totals) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int bin = value[i] % 4;
    atomicAdd(counter, 1);
    atomicMax(counter + 1, value[i]);
    atomicAdd(hist + bin, 1u);
    atomicAdd(&totals->count, value[i]);
    atomicAdd(totals->bins + bin, value[i]);
}
"""
    ),
    "cl": (
        """
typedef struct { int count; int bins[4]; } Totals;
__kernel void k(__global const int *value, __global int *counter, __global uint *hist, __global Totals *totals) {
    size_t i = get_global_id(0);
    int bin = value[i] % 4;
    atomic_inc(counter);
    atomic_max(counter + 1, value[i]);
    atomic_add(hist + bin, 1u);
    atomic_add(&totals->count, value[i]);
    atomic_add(totals->bins + bin, value[i]);
}
"""
    ),
    "metal": (
        """
#include <metal_stdlib>
using namespace metal;
struct Totals { atomic_int count; atomic_int bins[4]; };
kernel void k(device const int *value [[buffer(0)]], device atomic_int *counter [[buffer(1)]],
              device atomic_uint *hist [[buffer(2)]], device Totals *totals [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
    int amount = value[i], bin = amount % 4;
    atomic_fetch_add_explicit(counter, 1, memory_order_relaxed);
    atomic_fetch_max_explicit(counter + 1, amount, memory_order_relaxed);
    atomic_fetch_add_explicit(hist + bin, 1u, memory_order_relaxed);
    atomic_fetch_add_explicit(&totals->count, amount, memory_order_relaxed);
    atomic_fetch_add_explicit(totals->bins + bin, amount, memory_order_relaxed);
}
"""
    ),
}
HISTOGRAM["hip"] = HISTOGRAM["cu"]
VALUES = [5, 2, 7, 0, 1, 6, 3, 9]


@pytest.mark.parametrize("target", ["glsl", "hlsl", "slang", "wgsl", "spirv", "rust"])
@pytest.mark.parametrize("extension", ["cu", "hip", "cl", "metal"])
def test_a_histogram_counts_on_every_target(tmp_path, extension, target):
    code = translate(tmp_path, HISTOGRAM[extension], extension, target)
    if not (
        validators.available(target)
        and validators.command("spirv-as")
        and validators.command("spirv-dis")
    ):
        pytest.skip(f"no {target} compiler is installed")
    assembly = execution.as_spirv(target, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    values, counter, hist, totals = run_compute(
        tmp_path,
        binary,
        [("i", VALUES), ("i", [0, 0]), ("I", [0] * 4), ("i", [0] * 5)],
    )
    assert values == VALUES
    assert counter == [8, 9]
    assert hist == [1, 3, 2, 2]
    assert totals == [33, 0, 15, 8, 10]
