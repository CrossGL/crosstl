"""Single-precision CUDA and HIP square root converts its argument before the operation."""

import pytest

from .test_cuda_rounded_float_arguments import _results, _translate

SOURCE = """
using Wide = double;
extern "C" __global__ void square_root(INPUT a, float* out) {
    unsigned i = blockIdx.x;
    out[i + 1] = ::sqrtf(a[i]);
    out[i + 9] = sqrtf(a[i]);
    out[i + 17] = ::__fsqrt_rn(a[i]);
    out[i + 25] = __fsqrt_rn(a[i]);
}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("pointer", ["const Wide*", "double const *const"])
def test_both_square_root_functions_receive_a_float(tmp_path, suffix, pointer):
    source = SOURCE.replace("INPUT", pointer)
    code = _translate(tmp_path, suffix, source)
    assert code.count("sqrt(f32(a[i]))") == 4
    # An argument below half the least float subnormal first becomes signed
    # zero. Taking the double root first gives a normal float or a NaN.
    values = [0.0, -0.0, 2.0**-200, -(2.0**-200), 1.0, 4.0, 2.0**-151, 9.0]
    expected = [0.0, -0.0, 0.0, -0.0, 1.0, 2.0, 0.0, 3.0]
    _results(tmp_path, suffix, source, "d", values, expected * 4)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("imported", [False, True])
def test_exact_user_square_root_overload_is_visible_to_global_calls(
    tmp_path, suffix, imported
):
    helper = "__device__ float sqrtf(int x) { return x * 7.0f; }\n"
    if imported:
        helper = "namespace local {" + helper + "} using local::sqrtf;\n"
    source = helper + SOURCE.replace("INPUT", "const int*")
    code = _translate(tmp_path, suffix, source)
    assert code.count(" = sqrtf(a[i])") == 2
    assert code.count(" = sqrt(f32(a[i]))") == 2
    values = [i * i for i in range(8)]
    expected = [x * 7 for x in values] * 2 + list(range(8)) * 2
    _results(tmp_path, suffix, source, "i", values, expected)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_nested_calls_resolve_inside_out_once(tmp_path, suffix):
    source = """
    __device__ float sqrtf(int x) { return x * 7.0f; }
    extern "C" __global__ void square_root(const int* a, float* out) {
        unsigned i = blockIdx.x;
        unsigned j = i;
        out[i] = ::sqrtf(::sqrtf(a[j++]));
    }
    """
    code = _translate(tmp_path, suffix, source)
    assert code.count("j++") == 1
    assert " = sqrt(sqrtf(a[(j++)]))" in code
