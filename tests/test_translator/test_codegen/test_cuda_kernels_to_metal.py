"""CUDA kernels in Metal: the text must compile, and its values must be those that CUDA gives."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tests.metal_compiler import compile_where_available

COMPONENT_ADDRESSES = """
struct Pair { float4 v; float w; };
static __device__ void twice(float * p) { *p *= 2.0f; }
extern "C" __global__ void run(const float4 * in, float * out, Pair * pairs) {
    __shared__ float4 shared[4];
    const int i = threadIdx.x;
    float4 l = in[i];
    twice(&l.y);
    float * p = &l.z;
    *p += 1.0f;
    p[1] = 3.0f;
    twice(&pairs[i].v.w);
    shared[i] = l;
    twice(&shared[i].x);
    const float * q = &in[i].z;
    out[4 * i] = shared[i].x + q[1];
    out[4 * i + 1] = l.y;
    out[4 * i + 2] = l.z;
    out[4 * i + 3] = l.w;
}
"""

MIXED_SIGNS = """
extern "C" __global__ void run(const int * in, int * out, int n) {
    const int first = in[0];
    out[threadIdx.x] = min(first + threadIdx.x, n - 1);
    out[threadIdx.x + 4] = max(threadIdx.x * first, n) + min(threadIdx.x << first, n);
}
"""

NAMES_OF_TWO_KERNELS = """
static __device__ void put(float * to, float v) { float * next = to + 1; next[0] = v; }
static __device__ float get(const float * from) { return from[1]; }
extern "C" __global__ void write(const float * x, float * y) { put(y, x[blockIdx.x]); }
extern "C" __global__ void read(const float * y, float * x) { x[blockIdx.x] = get(y); }
"""

SHARED_ARRAYS_THROUGH_POINTERS = """
template <int n> static __device__ __forceinline__ void allocate(int ** ql, float2 ** dm, int ** qh) {
    (void)qh;
    __shared__ int   tile_qs[n * 4];
    __shared__ float tile_d[n * 2];
    *ql = tile_qs;
    *dm = (float2 *) tile_d;
}
template <int n> static __device__ void body(const int * in, float * out) {
    int * ql = nullptr; float2 * dm = nullptr; int * qh = nullptr;
    allocate<n>(&ql, &dm, &qh);
    ql[threadIdx.x + 4 * (n - 1)] = in[threadIdx.x];
    if (threadIdx.x < n) dm[threadIdx.x] = make_float2(threadIdx.x, in[threadIdx.x]);
    __syncthreads();
    const int k = 3 - threadIdx.x;
    out[threadIdx.x] = ql[k + 4 * (n - 1)] + 100 * dm[k % n].x;
}
extern "C" __global__ void run(const int * in, float * out) { body<2>(in, out); }
extern "C" __global__ void other(const int * in, float * out) { body<3>(in, out); }
"""


def to_metal(tmp_path, source, suffix=".cu"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    compile_where_available(tmp_path, metal)
    return metal


def without_spaces(text):
    return re.sub(r"\s+", "", text)


def test_the_address_of_a_component_goes_through_its_vector(tmp_path):
    # Apple's compiler: "address of vector element requested".
    metal = to_metal(tmp_path, COMPONENT_ADDRESSES)
    text = without_spaces(metal)
    assert not re.search(r"&[\w.\[\]]+\.[xyzw]\b", text)
    assert "((threadfloat*)&l+1)" in text
    assert re.search(r"\(\(devicefloat\*\)&pairs\[\w+\]\.v\+3\)", text)
    assert re.search(r"\(\(threadgroupfloat\*\)&shared\[\w+\]\)", text)
    assert re.search(r"\(\(constdevicefloat\*\)&in_?\[\w+\]\+2\)", text)


def test_min_of_a_signed_and_an_unsigned_sum_names_one_type(tmp_path):
    # `int + uint` is a `uint` in CUDA and in Metal, whose `min(uint, int)` is ambiguous.
    text = without_spaces(to_metal(tmp_path, MIXED_SIGNS))
    assert re.search(r"min\([^;]*,uint\([^;]*-1\)\)", text)
    assert re.search(r"max\([^;]*,uint\([^;]*n\)\)", text)


def test_two_kernels_name_their_buffers_alike(tmp_path):
    # `y` is written in one kernel and only read in the other.
    text = without_spaces(to_metal(tmp_path, NAMES_OF_TWO_KERNELS))
    assert re.search(r"voidput\w*\(devicefloat\*", text)
    assert re.search(r"floatget\w*\(constdevicefloat\*", text)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_function_hands_out_shared_arrays(tmp_path, suffix):
    text = to_metal(tmp_path, SHARED_ARRAYS_THROUGH_POINTERS, suffix)
    text = without_spaces(text)
    assert "threadgroupint" in text
    assert "**" not in text


VALUES = """
struct Pair { float4 v; float w; };
static __device__ void twice(float * p) { *p *= 2.0f; }
extern "C" __global__ void run(const float4 * in, float * out, Pair * pairs, int * numbers) {
    const int i = blockIdx.x;
    float4 l = in[i];
    twice(&l.y);
    float * p = &l.z;
    *p += 1.0f;
    p[1] = 3.0f;
    twice(&pairs[i].v.w);
    const float * q = &in[i].z;
    out[4 * i] = l.x + q[1];
    out[4 * i + 1] = l.y;
    out[4 * i + 2] = l.z;
    out[4 * i + 3] = l.w;
    const int first = numbers[0], n = numbers[1];
    numbers[2 + i] = min(first + blockIdx.x, n - 1);
    numbers[4 + i] = max(blockIdx.x * first, n);
}
"""


@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
def test_the_metal_text_has_the_values_of_cuda(tmp_path, target):
    metal = to_metal(tmp_path, VALUES)
    out, pairs, numbers = kernel_values(
        tmp_path,
        metal,
        target,
        [
            ("f", (1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0)),
            ("f", (0.0,) * 8),
            ("f", tuple(float(n) for n in range(16))),
            ("i", (-3, 9, 0, 0, 0, 0)),
        ],
        2,
    )[1:]
    assert out == [5.0, 4.0, 4.0, 3.0, 13.0, 12.0, 8.0, 3.0]
    expected = [float(n) for n in range(16)]
    expected[3], expected[11] = 6.0, 22.0
    assert pairs == expected
    # -3 and -2 are large unsigned numbers, and so is 1 * -3.
    assert numbers == [-3, 9, 8, 8, 9, -3]
