"""Metal's SIMD-group matrices, which each lane holds whole in Slang, SPIR-V and WGSL output."""

from __future__ import annotations

import struct

import pytest

from crosstl.translator.codegen.cooperative_matrix_refusals import (
    CooperativeMatrixLoweringUnsupportedError,
)
from crosstl.translator.codegen.spirv_values import UnsupportedSPIRVFeatureError
from tests.test_translator.test_memory_views import TARGETS, _results, _translate

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = HEADER + """template <typename T>
void work(device const T* in, threadgroup T* shared, device T* out, uint n) {
    simdgroup_matrix<T, 8, 8> a, b, c[3], d(3.0f);
    for (int i = 0; i < 3; i++) c[i] = make_filled_simdgroup_matrix<T, 8>(0.5f);
    simdgroup_load(a, in, n);
    for (int i = 0; i < 100; i++) shared[i] = in[i] - 20;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_load(b, shared, 10, ulong2(1, 2));
    simdgroup_multiply_accumulate(c[1], a, b, c[1]);
    simdgroup_multiply(c[2], b, a);
    simdgroup_store(c[1], out, 8);
    simdgroup_store(c[2] - c[1] + d, out + 64, 8);
    c[0] = a * b;
    simdgroup_store(c[0], out + 128, 9, 0, true);
}
kernel void run(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                device const uint* n [[buffer(2)]]) {
    threadgroup float shared[100];
    work<float>(in, shared, out, n[0]);
}
"""


def _words(numbers):
    return list(
        struct.unpack(f"<{len(numbers)}I", struct.pack(f"<{len(numbers)}f", *numbers))
    )


def _product(a, b):
    return [
        [sum(a[r][k] * b[k][c] for k in range(8)) for c in range(8)] for r in range(8)
    ]


@pytest.mark.parametrize("target", TARGETS)
def test_the_operations_compute_what_metal_computes(tmp_path, target):

    data = [float((7 * i + i // 9) % 41) for i in range(100)]
    buffers = [_words(data), [0] * 200, [11]]
    _in, out, _n = _results(tmp_path, target, KERNEL, ".metal", buffers)
    out = struct.unpack("<200f", struct.pack("<200I", *out))
    a = [[data[r * 11 + c] for c in range(8)] for r in range(8)]
    b = [[data[(r + 2) * 10 + c + 1] - 20 for c in range(8)] for r in range(8)]
    ab, ba = _product(a, b), _product(b, a)
    first = [ab[r][c] + 0.5 for r in range(8) for c in range(8)]
    second = [
        ba[r][c] - first[r * 8 + c] + 3 * (r == c) for r in range(8) for c in range(8)
    ]
    assert list(out[:64]) == first
    assert list(out[64:128]) == second
    third = [0.0] * 72
    for r in range(8):
        for c in range(8):
            third[c * 9 + r] = ab[r][c]
    assert list(out[128:200]) == third


@pytest.mark.parametrize("target", TARGETS)
def test_one_lane_stores_where_subgroup_functions_are_free(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    assert target == "vulkan" or "cgl_matrix_store_float_8x8" in code
    elected = {"slang": "WaveIsFirstLane()", "vulkan": "OpGroupNonUniformElect"}
    assert target == "wgsl" or elected[target] in code
    assert "subgroupElect" not in code


@pytest.mark.parametrize("target", TARGETS)
def test_a_transposed_load_from_an_origin_is_refused(tmp_path, target):
    source = HEADER + """kernel void run(device float* data [[buffer(0)]]) {
    simdgroup_float8x8 a;
    simdgroup_load(a, data, 8, ulong2(1, 2), true);
    simdgroup_store(a, data, 8);
}
"""
    with pytest.raises(
        (CooperativeMatrixLoweringUnsupportedError, UnsupportedSPIRVFeatureError)
    ):
        _translate(tmp_path, source, target)
