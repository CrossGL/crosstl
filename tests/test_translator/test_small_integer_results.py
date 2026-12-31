"""Results of 8- and 16-bit integers take part in arithmetic as ``int``, whatever expression gives them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [*(target for target in VALUE_TARGETS if target != "rust"), "metal"]

# Every expression with its value for A = 3 and B = 8 in the types unsigned short and unsigned char.
METAL = """
#include <metal_stdlib>
using namespace metal;
typedef TYPE T;
typedef SIGNED S;
struct Holder { T v; };
template <typename U> struct Box { U v; Box(U a) : v(a) {} };
template <typename U> U thrice(U x) { return x * U(3); }
template <typename U> U larger(U x, U y) { return max(x, y); }
template <typename U> U sum(vec<U, 2> x) { return x.x + x.y; }
T smaller(T a, T b) { return a < b ? a : b; }
kernel void k(device const T* values [[buffer(0)]], device const int* i [[buffer(1)]],
              device int* results [[buffer(2)]]) {
    T a = values[0], b = values[1];
%s
}
"""
METAL_LOCALS = "S C = S(i[1]); Holder s; s.v = A; Box<T> box = Box<T>(A); vec<T, 2> V = vec<T, 2>(A, B);"
METAL_VALUES = {
    "min(A, B)": 3,
    "max(A, B)": 8,
    "clamp(B, A, T(5))": 5,
    "max3(A, B, A)": 8,
    "median3(A, B, B)": 8,
    "abs(A)": 3,
    "absdiff(A, B)": 5,
    "absdiff(C, S(2))": 5,
    "popcount(A)": 2,
    "ctz(B)": 3,
    "hadd(A, B)": 5,
    "addsat(A, B)": 11,
    "subsat(A, B)": 0,
    "extract_bits(B, 3, 2)": 1,
    "select(A, B, i[0] > 1)": 8,
    "T(i[0])": 2,
    "min(A, B) + A": 6,
    "min(A, B) << 2": 12,
    "max(min(A, B), T(1))": 3,
    "min(V, V.yx).x": 3,
    "max(V.x, V.y)": 8,
    "simd_sum(T(simd_is_first() ? A : 0))": 3,
    "simd_max(A)": 3,
    "quad_max(B)": 8,
    "quad_broadcast(A, 0)": 3,
    "s.v": 3,
    "box.v * 2": 6,
    "Box<T>(A).v": 3,
    "max(box.v, B)": 8,
    "thrice<T>(A)": 9,
    "thrice<T>(min(A, B))": 9,
    "larger(A, B)": 8,
    "sum(V)": 11,
    "smaller(A, B)": 3,
    "as_type<TYPE>(SIGNED(i[1]))": 7,
}
CUDA = """
typedef TYPE T;
typedef SIGNED S;
struct Holder { T v; };
template <typename U> struct Box { U v; __device__ Box(U a) : v(a) {} };
template <typename U> __device__ U thrice(U x) { return x * U(3); }
template <typename U> __device__ U larger(U x, U y) { return max(x, y); }
__device__ T smaller(T a, T b) { return a < b ? a : b; }
__global__ void k(const T* values, const int* i, int* results) {
    T a = values[0], b = values[1];
%s
}
"""
CUDA_LOCALS = "S C = S(i[1]); Holder s; s.v = A; Box<T> box = Box<T>(A);"
CUDA_VALUES = {
    "min(A, B)": 3,
    "max(A, B)": 8,
    "abs(A)": 3,
    "min(C, B)": 7,
    "max(A, C)": 7,
    "min(A, 5)": 3,
    "__popc(A)": 2,
    "T(i[0])": 2,
    "min(A, B) + A": 6,
    "min(A, B) << 2": 12,
    "max(min(A, B), T(1))": 3,
    "s.v": 3,
    "box.v * 2": 6,
    "Box<T>(A).v": 3,
    "max(box.v, B)": 8,
    "thrice(A)": 9,
    "thrice(min(A, B))": 9,
    "larger(A, B)": 8,
    "smaller(A, B)": 3,
}
OPENCL = """
typedef TYPE T;
typedef SIGNED S;
typedef struct { T v; } Holder;
T smaller(T a, T b) { return a < b ? a : b; }
__kernel void k(__global const T* values, __global const int* i, __global int* results) {
    T a = values[0], b = values[1];
%s
}
"""
OPENCL_LOCALS = "S C = (S)i[1]; Holder s; s.v = A;"
OPENCL_VALUES = {
    "min(A, B)": 3,
    "max(A, B)": 8,
    "clamp(B, A, (T)5)": 5,
    "abs(A)": 3,
    "abs_diff(A, B)": 5,
    "abs_diff(C, (S)2)": 5,
    "popcount(A)": 2,
    "hadd(A, B)": 5,
    "add_sat(A, B)": 11,
    "sub_sat(A, B)": 0,
    "(T)i[0]": 2,
    "min(A, B) + A": 6,
    "min(A, B) << 2": 12,
    "s.v": 3,
    "smaller(A, B)": 3,
}
SOURCES = {
    ".metal": (METAL, METAL_LOCALS, METAL_VALUES, "char"),
    ".cu": (CUDA, CUDA_LOCALS, CUDA_VALUES, "signed char"),
    ".cl": (OPENCL, OPENCL_LOCALS, OPENCL_VALUES, "char"),
}


def _program(suffix, small, signed, target):
    template, local, values, _ = SOURCES[suffix]
    if target == "directx":
        # DXC refuses quads in a group of one invocation when it writes SPIR-V.
        values = {name: value for name, value in values.items() if "quad" not in name}
    lines = [
        f"    {{ T A = a, B = b; {local}\n"
        f"      results[{2 * index}] = (({expression}) - 70000) / 2;\n"
        f"      results[{2 * index + 1}] = ({expression}) > -1; }}"
        for index, expression in enumerate(values)
    ]
    source = template % "\n".join(lines)
    if suffix != ".cu":
        small = small.replace("unsigned ", "u")
    return source.replace("TYPE", small).replace("SIGNED", signed), values


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("small", ["unsigned short", "unsigned char"])
@pytest.mark.parametrize("suffix", list(SOURCES))
def test_results_of_small_integers_are_promoted(tmp_path, suffix, small, target):
    signed = "short" if small == "unsigned short" else SOURCES[suffix][3]
    source, values = _program(suffix, small, signed, target)
    options = (
        {"source_options": {"threadgroup_size": [1, 1, 1]}} if suffix == ".cu" else {}
    )
    if target == "metal":
        path = tmp_path / f"kernel{suffix}"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False, **options)
        suffix, target = ".metal", "vulkan"
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    buffers = [
        ("H" if small == "unsigned short" else "B", [3, 8, 0, 0]),
        ("i", [2, 7]),
        ("i", [0] * (2 * len(values))),
    ]
    if target != "slang":
        options["narrow_buffer_layout"] = "source"
    results = kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
        **options,
    )[2]
    wrong = {
        expression: results[2 * index : 2 * index + 2]
        for index, (expression, value) in enumerate(values.items())
        if results[2 * index : 2 * index + 2] != [-((70000 - value) // 2), 1]
    }
    assert not wrong
