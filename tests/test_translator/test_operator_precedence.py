"""Operators bind as each source language says: Rust and Mojo compare after ``&``, ``^`` and ``|``, C before them."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

RUST = """
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [u32]) {
    let c = o[0];
    if c & 1 != 0 { o[1] = 1; }
    o[2] = if c | 4 == 7 && c ^ 1 < 3 { 2 } else { 3 };
    o[3] = (c << 1 & 3 + 1 == 4) as u32;
}
"""
MOJO = """
from gpu import thread_idx
fn k(o: UnsafePointer[UInt32]):
    var c = o[Int(thread_idx.x)]
    if c & 1 != 0:
        o[1] = 1
    o[2] = 2 if c | 4 == 7 and c ^ 1 < 3 else 3
    o[3] = 1 if not c << 1 & 3 + 1 != 4 else 0
"""
TARGETS = ["directx", "opengl", "vulkan", "wgsl"]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source, suffix", [(RUST, ".rs"), (MOJO, ".mojo")])
def test_bitwise_operators_bind_before_comparisons(tmp_path, source, suffix, target):
    (words,) = kernel_values(
        tmp_path, source, target, [("I", [3, 0, 0, 0])], 1, suffix=suffix
    )
    assert list(words) == [3, 1, 2, 1]


def test_a_mojo_comparison_chain_holds_equality_too(tmp_path):
    path = tmp_path / "kernel.mojo"
    path.write_text(
        "fn k(o: UnsafePointer[Int32]):\n    if o[0] == o[1] == o[2]:\n        o[3] = 1\n"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "((o[0] == o[1]) && (o[1] == o[2]))" in code


LITERALS = """
__global__ void k(int* o) {
    int a = o[0];
    unsigned u = o[1];
    if (0 == a) o[2] = 1;
    o[3] = 2 + 3 != a;
    o[4] = -1 < a;
    o[5] = 3 >= u;
    o[6] = 5 / 3;
    o[7] = -7 % 4 + (7 / 2 << 1);
    o[8] = (6 * 2) % (a + 1);
    o[9] = 1 << (a & 3);
    o[10] = (a < 2) << 3;
    o[11] = (a < 2) + (u < 2);
}
"""


def _translated(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(LITERALS)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["mojo", "opencl"])
def test_literals_and_truth_values_take_part_in_arithmetic(tmp_path, target):
    code = _translated(tmp_path, target)
    if validators.available(target):
        result = validators.validate(target, code, "compute")
        assert result.accepted, result.log


def test_mojo_divides_literals_as_integers(tmp_path):
    code = _translated(tmp_path, "mojo")
    # Mojo's ``5 / 3`` is a Float64, and its own remainder of ``-7`` by ``4`` is 1.
    assert "o[6] = 1\n" in code
    assert "o[7] = (_crossgl_remainder(Int32((-7)), 4) + (3 << 1))" in code
    assert "(Int32(0) == a)" in code


def test_opencl_passes_a_read_only_buffer_to_a_function_that_only_reads(tmp_path):
    path = tmp_path / "kernel.cu"
    path.write_text("""
struct Max { __device__ float operator()(float a, float b) const { return fmaxf(a, b); } };
template <class Op> __device__ float fold(const float* v, int n, float init, Op op) {
    for (int i = 0; i < n; ++i) init = op(init, v[i]);
    return init;
}
__global__ void k(const float* a, float* o) { o[threadIdx.x] = fold(a + 4, 4, 0.0f, Max()); }
""")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "__global const float* a" in code or "const __global float* a" in code


def test_the_result_of_a_generic_mojo_function_has_the_type_of_its_argument(tmp_path):
    path = tmp_path / "kernel.mojo"
    path.write_text("""
from gpu import thread_idx
fn lerp[T: DType, N: Int](a: SIMD[T, N], b: SIMD[T, N], t: SIMD[T, N]) -> SIMD[T, N]:
    return a + (b - a) * t
fn k(o: UnsafePointer[Float32]):
    var v = lerp(SIMD[DType.float32, 4](o[1]), SIMD[DType.float32, 4](1), SIMD[DType.float32, 4](0.5))
    o[Int(thread_idx.x)] = v.reduce_add()
""")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "(((v.x + v.y) + v.z) + v.w)" in code
