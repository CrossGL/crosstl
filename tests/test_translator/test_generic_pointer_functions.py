"""Generic functions that take pointers, in the languages without pointers into buffers."""

import struct

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """
struct P { float x; int y; };
template <typename T> __device__ void swap_in(T* v, int i) { v[i] = v[i ^ 1]; }
template <typename T> __device__ T total(const T* v, int n) {
    T s = T(0);
    for (int i = 0; i < n; ++i) s += v[i];
    return s;
}
template <typename T> __device__ T twice(const T* v) {
    T l[2] = {v[0], v[1]};
    return total(l, 2) + total(v + 1, 2);
}
template <typename A, typename B> __device__ void copy(A* a, const B* b, int n) {
    for (int i = 0; i < n; i++) a[i] = A(b[i]);
}
template <typename S> __device__ int second(const S* s) { return s[1].y; }
extern "C" __global__ void run(float* o, int* p, float4* f, P* s) {
    swap_in(p, 2);
    swap_in(f, 1);
    swap_in(o + 1, 1);
    o[3] = total(p, 3) + twice(&o[4]) + twice<int>(p);
    copy(o + 7, p, 2);
    p[7] = second(s);
}
"""


def _floats(*values):
    return list(
        struct.unpack(f"<{len(values)}I", struct.pack(f"<{len(values)}f", *values))
    )


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_pointers_name_the_type_of_a_generic_function(tmp_path, target):
    buffers = [
        _floats(1, 2, 3, 4, 5, 6, 7, 8, 9),
        [10, 20, 30, 40, 0, 0, 0, 0],
        _floats(1, 2, 3, 4, 5, 6, 7, 8),
        [0, 11, 0, 22],
    ]
    o, p, f, _ = _results(tmp_path, target, SOURCE, ".cu", buffers)
    # p is [10, 20, 40, 40]: 70 + (5 + 6) + (6 + 7) + (10 + 20) + (20 + 40).
    assert o == _floats(1, 2, 2, 184, 5, 6, 7, 10, 20)
    assert p == [10, 20, 40, 40, 0, 0, 0, 22]
    assert f == _floats(1, 2, 3, 4, 1, 2, 3, 4)


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
@pytest.mark.parametrize("element", ["float2", "float4", "int4"])
def test_a_function_takes_a_buffer_of_vectors(tmp_path, element, target):
    source = (
        f"__device__ void second({element}* v, int i) {{ v[i] = v[i ^ 1]; }}\n"
        f'extern "C" __global__ void run({element}* f) {{ second(f, 1); }}\n'
    )
    lanes = int(element[-1])
    buffers = [list(range(1, 2 * lanes + 1))]
    (f,) = _results(tmp_path, target, source, ".cu", buffers)
    assert f == [*range(1, lanes + 1)] * 2
