"""8- and 16-bit unsigned integers are promoted to ``int`` before arithmetic, as C, MSL, CUDA and OpenCL C do.

``uchar t; t - 5`` gave 4294967294 in HLSL, Metal and WGSL output and 254 in OpenCL C, for a ``t`` of 3.
"""

from __future__ import annotations

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_compound_conversions import (
    TARGETS,
    _translate,
    _values,
)

# Statements and the value of ``r`` after them, where ``u`` is 2, ``t`` and ``w`` are 3 and ``s`` is -5.
DECLARED = "uchar t = u + 1; ushort w = u + 1; short s = -5; int n = -20; "
CASES = [
    ("r = float(t - 5) * 2.0f;", -4),
    ("r = float(w - 5) * 2.0f;", -4),
    ("r = (t + s) / 2;", -1),
    ("r = (w + s) / 2;", -1),
    ("r = (t + 1 - 6) / 2;", -1),
    ("r = ((t & 15) - (w | 4)) / 2;", -2),
    ("r = float(-t);", -3),
    ("r = float(~w);", -4),
    ("r = -t / 2;", -1),
    ("r = n / t;", -6),
    ("r = n % w;", -2),
    ("r = t * s / 2;", -7),
    ("r = s < t ? 1 : 0;", 1),
    ("r = w > n ? 1 : 0;", 1),
    ("r = (t - 5) >> 1;", -1),
    ("r = (u > 1 ? -9 : t) / 2;", -4),
    ("r = (w << 30) / 2;", -536870912),
    ("n /= t; r = n;", -6),
    ("n %= w; r = n;", -2),
    ("r = (t - 5u) / 2;", 2147483647),
    ("uchar x[2] = {1, 2}; r = (x[u - 2] - x[u - 1]) / 1.0f;", -1),
    ("r = (t << 4 | 1) + (t >> 1);", 50),
]


def _cases():
    return [DECLARED + code for code, _ in CASES]


@pytest.mark.parametrize("target", TARGETS)
def test_small_unsigned_integers_compute_as_int(tmp_path, target):
    values = _values(
        tmp_path, _translate(tmp_path, _cases(), target), target, len(CASES)
    )
    assert dict(zip((code for code, _ in CASES), values)) == dict(CASES)


@pytest.mark.parametrize(
    "target,expected",
    [
        ("metal", "int(t) - 5"),
        ("directx", "int(t) - 5"),
        ("wgsl", "i32(t) - 5"),
        ("opencl", "((int)(t)) - 5"),
        # rust-gpu extends by the sign of the target type, so the byte widens as unsigned first.
        ("rust", "((t as u32) as i32) - 5"),
        ("mojo", "Int32(t) - 5"),
    ],
)
def test_the_promotion_is_written_out(tmp_path, target, expected):
    path = tmp_path / "kernel.cu"
    path.write_text("""__device__ int half_of(unsigned char t) { return (t - 5) / 2; }
extern "C" __global__ void run(int* o) { o[0] = half_of((unsigned char)o[1]); }
""")
    assert expected in crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["metal", "directx"])
def test_arithmetic_that_cannot_be_negative_keeps_its_type(tmp_path, target):
    code = _translate(tmp_path, ["uchar t = u; r = ((t & 15) << 4) + 1;"], target)
    assert "int(t)" not in code.replace("uint(t)", "")


def test_glsl_widens_a_byte_that_meets_an_int(tmp_path):
    path = tmp_path / "shader.comp"
    path.write_text("""#version 450
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { int o[]; };
void main() { uint8_t t = uint8_t(o[1]); o[0] = (t - 5) / 2; }
""")
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "int(t)" in code and "uint(t)" not in code


ADDRESSES = """#include <metal_stdlib>
using namespace metal;
struct Block { uchar head[4]; uchar bits[12]; };
uint picked(device const Block* block, short row, thread uchar* own) {
    const short column = 1;
    device const uchar* from = block->bits + 2 * column + row;
    thread uchar* kept = own + 1 + row;
    return from[0] * 100 + kept[0];
}
kernel void run(device const Block* blocks [[buffer(0)]], device int* o [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {
    uchar own[4] = {5, 6, 7, 8};
    o[i] = picked(blocks + 1, short(i), own);
}
"""


def test_the_address_of_a_byte_is_not_promoted(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(ADDRESSES)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "int(&" not in code
    assert "bits[0] + 2 * column + row" in code


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_values_behind_an_address_of_bytes(tmp_path, target):
    # The targets hold each byte of a buffer in 32 bits.
    buffers = [("i", list(range(32))), ("i", [0] * 2)]
    values = kernel_values(tmp_path, ADDRESSES, target, buffers, 2)
    assert values[1] == [2206, 2307]
