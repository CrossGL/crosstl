"""References into library arrays and matrix columns that members return, ``*this``, and the scope of parameters."""

import pytest

from tests.test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T, uint N>
struct Fixed {
    array<T, N> v;
    thread T& operator[](uint i) { return v[i]; }
    Fixed copy() const { Fixed r = *this; r.v[0] += 1; return r; }
};
struct Mixed {
    float3x3 m;
    array<array<int, 4>, 2> t;
    array<int2, 2> c[3];
    thread float3& operator[](uint i) { return m[i]; }
    thread int& at(uint i, uint j) { return t[i][j]; }
    thread int2& cell(uint i, uint j) { return c[i][j]; }
};
// `o` is a structure here and a buffer in the kernel.
int first(Fixed<int, 3> o) { return o[0]; }
kernel void run(device int* o [[buffer(0)]]) {
    Fixed<int, 3> x;
    x[0] = 4; x[1] = 5; x[2] = 6;
    o[0] = x[0] * 100 + x[1] * 10 + x[2];
    o[1] = first(x.copy()) + first(x);
    Mixed y;
    y[1] = float3(2, 3, 4);
    y[1].x = 7;
    o[2] = int(y.m[1].x * 100 + y.m[1].y * 10 + y.m[1].z);
    y.at(1, 2) = 8;
    y.cell(2, 1).y = 9;
    o[3] = y.t[1][2] * 10 + y.c[2][1].y;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_accessors_write_the_storage_they_name(tmp_path, target):
    words = _results(tmp_path, target, SOURCE, ".metal", [[0] * 4])[0]
    assert words == [456, 9, 734, 89]
