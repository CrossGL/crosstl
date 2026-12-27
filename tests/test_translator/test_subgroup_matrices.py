"""Metal's ``simdgroup_matrix`` runs as loops over its elements on targets without such a type.

Every target but Metal refused these matrices, and so the matrix products of ggml, candle and PyTorch.
"""

from __future__ import annotations

import itertools
import random
import shutil
import struct

import pytest

import crosstl
from crosstl.translator.semantics.subgroup_matrices import (
    SubgroupMatrixUnsupportedError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "vulkan",
    "wgsl": "wgsl",
    "slang": "slang",
}
# The matrices of a subgroup of 8 lanes, of fewer lanes than a matrix has columns, and of one lane.
THREADS = (32, 5, 1)
SIZE, STRIDE = 8, 11
OUTPUT = 410

HEADER = "#include <metal_stdlib>\n#include <metal_simdgroup_matrix>\nusing namespace metal;\n"
KERNEL = HEADER + """
static void scale(thread simdgroup_float8x8& m, simdgroup_float8x8 by) { m = m * by; }
kernel void run(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                device float* c [[buffer(2)]], device const int* stride [[buffer(3)]]) {
  simdgroup_float8x8 ma, mb;
  simdgroup_load(ma, a + 3, stride[0]);
  simdgroup_load(mb, b, 8, 0, true);
  simdgroup_float8x8 mc[2];
  for (short i = 0; i < 2; i++) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.5f);
  simdgroup_multiply_accumulate(mc[0], ma, mb, mc[0]);
  simdgroup_store(mc[0], c, 8);
  simdgroup_multiply(mb, ma, mb);
  simdgroup_store(mb, c + 64, 8);
  for (short i = 0; i < 1; i++) { simdgroup_float8x8 twice[2]; simdgroup_load(twice[1], b, 8); }
  simdgroup_float8x8 twice = simdgroup_float8x8(2.0f);
  simdgroup_store(ma * twice + mc[1] - ma, c + 128, 9, ulong2(0, 0), true);
  scale(ma, twice);
  mc[1] = ma;
  simdgroup_store(-mc[1], &c[216], 8);
  simdgroup_load(ma, a, 10, ulong2(stride[0] - 9, 2));
  uint2 origin = uint2(3, 1);
  simdgroup_store(ma, c + 300, 12, ulong2(origin));
}
"""


def _translate(tmp_path, source, target, threads=32):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": (threads, 1, 1)},
    )


def _expected(a, b):
    """What the kernel writes: the four 8 x 8 results, and -7 where it writes nothing."""
    cells = [(row, column) for row in range(SIZE) for column in range(SIZE)]
    left = {(i, j): a[3 + i * STRIDE + j] for i, j in cells}
    right = {(i, j): b[j * SIZE + i] for i, j in cells}
    out = [-7.0] * OUTPUT
    for i, j in cells:
        product = sum(left[i, k] * right[k, j] for k in range(SIZE))
        out[i * 8 + j] = product + 0.5
        out[64 + i * 8 + j] = product
        out[128 + j * 9 + i] = left[i, j] + 0.5
        out[216 + i * 8 + j] = -2 * left[i, j]
        out[300 + (1 + i) * 12 + 3 + j] = a[(2 + i) * 10 + 2 + j]
    return out


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("threads", THREADS)
def test_operations_give_the_values_of_matrix_algebra(tmp_path, target, threads):
    code = _translate(tmp_path, KERNEL, target, threads)

    language = TARGETS[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly, code
    values = random.Random(3)
    a = [values.randrange(-8, 8) / 2 for _ in range(100)]
    b = [values.randrange(-8, 8) / 4 for _ in range(64)]
    buffers = [
        struct.pack("<100f", *a),
        struct.pack("<64f", *b),
        struct.pack(f"<{OUTPUT}f", *[-7.0] * OUTPUT),
        struct.pack("<i", STRIDE),
    ]
    written = _run(tmp_path, env, assembly, buffers)[2]
    assert list(struct.unpack(f"<{OUTPUT}f", written)) == _expected(a, b)


@pytest.mark.parametrize("target", (*TARGETS, "cuda", "hip", "rust", "mojo"))
def test_no_target_keeps_the_matrix_type(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    assert "simdgroup" not in code and "CooperativeMatrix" not in code


def test_metal_keeps_its_matrices(tmp_path):
    code = _translate(tmp_path, KERNEL, "metal")
    assert "simdgroup_multiply_accumulate(" in code and "cgl_matrix" not in code


def test_a_lane_computes_only_the_elements_it_stores(tmp_path):
    code = _translate(tmp_path, KERNEL, "directx")
    lanes, lane = "WaveActiveSum(1u)", "WavePrefixSum(1u)"
    assert code.count(lanes) == code.count(lane) >= 1


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "wgsl", "slang"))
def test_a_transposed_transfer_at_an_origin_is_refused(tmp_path, target):
    source = KERNEL.replace("ulong2(0, 0)", "ulong2(1, 0)")
    with pytest.raises(SubgroupMatrixUnsupportedError, match="origin"):
        _translate(tmp_path, source, target)


# As in PyTorch's Cholesky factorization: the address of what a function returns by reference.
ELEMENTS = HEADER + """
template <bool lower>
inline device float& at(device float* a, uint row, uint column, uint n) {
    if (lower) { return a[row * n + column]; } else { return a[column * n + row]; }
}
[[max_total_threads_per_threadgroup(32)]]
kernel void multiply(device float* a [[buffer(0)]], constant uint& n [[buffer(1)]]) {
    simdgroup_float8x8 left, right, product;
    simdgroup_load(left, &at<true>(a + 1, 0, 8, n), n, 0, false);
    simdgroup_load(right, &at<false>(a + 1, 0, 8, n), n, 0, true);
    simdgroup_multiply(product, left, right);
    simdgroup_store(product, &at<true>(a + 1, 8, 8, n), n);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_pointer_to_what_a_function_returns(tmp_path, target):
    n = 16
    values = [float((7 * i) % 13 - 6) for i in range(n * n + 1)]
    written, _size = kernel_values(
        tmp_path, ELEMENTS, target, [("f", values), ("I", [n])], 1
    )

    def element(row, column):
        return values[1 + row * n + column]

    expected = list(values)
    for row, column in itertools.product(range(8), repeat=2):
        expected[1 + (8 + row) * n + 8 + column] = sum(
            element(row, 8 + k) * element(8 + column, k) for k in range(8)
        )
    assert written == expected
