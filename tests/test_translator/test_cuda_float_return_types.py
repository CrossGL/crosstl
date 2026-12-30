"""The half and bfloat16 conversion functions return one float."""

import pytest

import crosstl
from crosstl.backend.CUDA.arithmetic_types import function_type


@pytest.mark.parametrize(
    "suffix,kind", [("cu", "__nv_bfloat16"), ("hip", "__hip_bfloat16")]
)
def test_round_only_once_before_extrema(tmp_path, suffix, kind):
    source = """
    extern "C" __global__ void bounds(const __half* x, const BT* y, float* out) {
        unsigned i = threadIdx.x;
        out[i] = fminf(__half2float(x[i]), __bfloat162float(y[i]));
        out[i + 64] = fmaxf(::__bfloat162float(y[i]), ::__half2float(x[i]));
    }
    """
    path = tmp_path / ("bounds." + suffix)
    path.write_text(source.replace("BT", kind))
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "fmin(f32(x[i]), f32(y[i]))" in code
    assert "fmax(f32(y[i]), f32(x[i]))" in code
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "fmin(float(x[i]), float(y[i]))" in metal
    assert "fmax(float(y[i]), float(x[i]))" in metal


@pytest.mark.parametrize(
    "name,scalar",
    [
        ("__half2float", "__half"),
        ("__half2float", "half"),
        ("__bfloat162float", "__nv_bfloat16"),
        ("__bfloat162float", "__hip_bfloat16"),
    ],
)
def test_only_the_scalar_intrinsic_signature_proves_the_result(name, scalar):
    assert function_type(name, [scalar]) == "float"
    assert function_type("::" + name, [f"const {scalar}&"]) == "float"
    assert function_type("user::" + name, [scalar]) is None
    for arguments in ([], [None], ["double"], [scalar + "*"], [scalar, scalar]):
        assert function_type(name, arguments) is None


def test_declared_double_overload_still_needs_conversion(tmp_path):
    path = tmp_path / "shadow.cu"
    path.write_text("""
    __device__ double __half2float(double x) { return x * 2.0; }
    extern "C" __global__ void bounds(const double* x, const float* y, float* out) {
        unsigned i = threadIdx.x;
        out[i] = fminf(__half2float(x[i]), y[i]);
    }
    """)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "fmin(f32(__half2float(x[i])), y[i])" in code
