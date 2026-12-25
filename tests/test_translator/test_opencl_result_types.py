"""Overloaded OpenCL C functions take the type of an image read and of an atomic function's result."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

ATOMICS = """
__kernel void run(__global uint* out, __global volatile int* words,
                  __global volatile atomic_uint* counters) {
    float a = as_float(atomic_add(&words[0], 1));
    float b = as_float(atomic_load(&counters[1]));
    float c = as_float(atomic_fetch_add_explicit(counters + 2, 1u, memory_order_relaxed));
    out[0] = (uint)(a + b * 10.0f + c * 100.0f);
    out[1] = popcount(atomic_fetch_or(counters, 4u));
    out[2] = as_uint(as_float(atomic_inc(words + 1)) * 2.0f);
}
"""

IMAGES = """
__kernel void run(__read_only image2d_t image, __read_only image2d_depth_t depths, __global uint* out) {
    int2 p = (int2)(get_global_id(0), get_global_id(1));
    uint4 texel = as_uint4(read_imagef(image, p));
    out[p.x] = as_uint(read_imagef(image, p).x) ^ texel.w ^ as_uint(read_imagef(depths, p));
}
"""


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_results_of_atomic_functions_are_reinterpreted(tmp_path, target):
    out, _, counters = kernel_values(
        tmp_path,
        ATOMICS,
        target,
        [
            ("I", [0] * 4),
            ("i", [_bits(3.0), _bits(1.5), 0, 0]),
            ("I", [0xFF00, _bits(5.0), _bits(7.0), 0]),
        ],
        1,
        suffix=".cl",
    )
    assert out[:3] == [753, 8, _bits(3.0)]
    assert counters[0] == 0xFF04


def test_texels_are_reinterpreted(tmp_path):
    source = tmp_path / "run.cl"
    source.write_text(IMAGES)
    code = crosstl.translate(str(source), backend="crossgl")
    assert code.count("floatBitsToUint(") == 3
    assert "as_uint" not in code
    for target in ("metal", "directx", "vulkan", "opengl", "wgsl", "slang", "cuda"):
        assert crosstl.translate(str(source), backend=target)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_mojo_pointers_marked_mutable_are_written(tmp_path, target):
    source = """
fn double_all(src: UnsafePointer[Float32, mut=False], dst: UnsafePointer[Float32, mut=True]):
    var i = Int(global_idx.x)
    if i < 4:
        dst[i] = src[i] * 2.0
"""
    _, out = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [1.0, 2.0, 3.0, 4.0]), ("f", [0.0] * 4)],
        4,
        suffix=".mojo",
    )
    assert out == [2.0, 4.0, 6.0, 8.0]
