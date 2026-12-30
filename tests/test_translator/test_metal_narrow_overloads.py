"""Overloads that only a narrow integer tells apart, which Metal output writes as 32-bit integers."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SOURCE = """
__device__ int f(unsigned char a) { return a; }
__device__ int f(unsigned a) { return a + 100; }
__device__ int g(signed char a) { return a; }
__device__ int g(int a) { return a + 100; }
__device__ int g(short a) { return a + 200; }
__device__ int h(uchar2 a) { return a.y; }
__device__ int h(uint2 a) { return a.y + 100; }
__device__ int p(int a) { return a; }
__device__ int p(unsigned a) { return a + 100; }
__device__ int p(float a) { return a + 200; }
__global__ void k(int* o, const int* a) {
    int i = blockIdx.x;
    unsigned char b = a[i];
    signed char c = a[i];
    short s = a[i];
    int* r = o + 9 * i;
    r[0] = f(b);
    r[1] = f((unsigned)a[i]);
    r[2] = g(c);
    r[3] = g(a[i]);
    r[4] = g(s);
    r[5] = h(make_uchar2(1, b));
    r[6] = h(make_uint2(1, a[i]));
    // An integer smaller than int is promoted to int, and never converted to unsigned or float.
    r[7] = p(s);
    r[8] = p(b);
}
"""
VALUES = [3, 77]


def _expected(value):
    return [
        value,
        value + 100,
        value,
        value + 100,
        value + 200,
        value,
        value + 100,
        value,
        value,
    ]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_each_overload_has_its_own_name(tmp_path, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), "metal", format_output=False)
    signatures = re.findall(r"^int (\w+\([^)]*\)) \{", code, re.MULTILINE)
    assert len(signatures) == 10
    assert len(set(signatures)) == 10


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["metal", "opengl", "wgsl"])
def test_each_call_takes_the_overload_that_cpp_takes(tmp_path, suffix, target):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip(f"no validator for {target}")
    buffers = [("i", [0] * 18), ("i", VALUES)]
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    source = SOURCE
    if target == "metal":
        path = tmp_path / f"source{suffix}"
        path.write_text(SOURCE)
        source = crosstl.translate(str(path), "metal", format_output=False, **options)
        suffix, target, options = ".metal", "opengl", {}
    result = kernel_values(
        tmp_path, source, target, buffers, 2, suffix=suffix, **options
    )
    assert list(result[0]) == [item for value in VALUES for item in _expected(value)]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_metal_promotes_small_unsigned_arguments_to_int(tmp_path, target):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    int f(int x) { return x + 1; }
    int f(uint x) { return x + 2; }
    kernel void k(device int* out [[buffer(0)]]) {
        uchar a = 255;
        ushort b = 65535;
        out[0] = f(a);
        out[1] = f(b);
        out[2] = f(255u);
        out[3] = f(65535u);
    }
    """
    assert list(kernel_values(tmp_path, source, target, [("i", [0] * 4)], 1)[0]) == [
        256,
        65536,
        257,
        65537,
    ]
