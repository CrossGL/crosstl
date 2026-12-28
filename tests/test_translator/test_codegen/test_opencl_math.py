"""Exact OpenCL C math overloads and out-parameter handling."""

import pytest

import crosstl
from crosstl.translator.codegen.opencl_refusals import OpenCLLoweringRefused
from crosstl.translator.semantics import UndeclaredFunctionError

from .opencl_check import translate


def _shader(body, helpers=""):
    return f"""shader Math {{
        {helpers}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer float* o;
            void main() {{ {body} }}
        }}
    }}"""


def _math(tmp_path, body):
    return translate(tmp_path, _shader(body), "probe.cgl")


def test_accuracy_classes_and_power_operands_are_preserved(tmp_path):
    code = _math(
        tmp_path,
        """
        vec2 x = vec2(o[0], o[1]);
        ivec2 exponents = ivec2(-3, 2);
        vec2 y = pown(native_sin(x), exponents) + rootn(half_cos(x), exponents);
        o[0] = fast_distance(maxmag(x, y), minmag(x, y));
    """,
    )
    assert "pown(native_sin(x), exponents)" in code
    assert "rootn(half_cos(x), exponents)" in code
    assert "fast_distance(maxmag(x, y), minmag(x, y))" in code
    assert "cl_khr_fp16" not in code


def test_output_arguments_use_their_own_types_and_preserve_unary_fract(tmp_path):
    code = _math(
        tmp_path,
        """
        float x = o[0];
        int signum;
        float c;
        o[1] = fract(x, o[2]);
        o[3] = sincos(x, c);
        o[4] = lgamma_r(x, signum);
        o[5] = c + float(signum) + fract(x);
    """,
    )
    assert "fract(x, &o[2])" in code
    assert "sincos(x, &c)" in code
    assert "lgamma_r(x, &signum)" in code
    assert "floor(" in code


def test_output_to_vector_lane_is_copied_back(tmp_path):
    code = _math(
        tmp_path,
        """
        vec2 y = vec2(0.0);
        o[0] = sincos(o[0], y.x);
        o[1] = y.x;
    """,
    )
    assert "sincos(o[0], &cgl_argument" in code
    assert "y.x = cgl_argument" in code


def test_remquo_matches_the_quotient_shape_and_copies_back_one_lane(tmp_path):
    code = _math(
        tmp_path,
        """
        dvec2 x = dvec2(o[0], o[1]);
        ivec2 q;
        dvec2 r = remquo(x, dvec2(2.0), q);
        o[2] = float(r.x + r.y) + float(q.y);
        o[3] = remquo(o[0], o[1], q.x);
        o[4] = float(q.x);
    """,
    )
    assert "double2 r = remquo(x," in code and ", &q)" in code
    assert "remquo(o[0], o[1], &cgl_argument" in code
    assert "q.x = cgl_argument" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_remquo_keeps_double_operands_and_writes_the_quotient(tmp_path, suffix):
    code = translate(
        tmp_path,
        """
        extern "C" __global__ void probe(double* data, int* quotients) {
            int i = threadIdx.x;
            int q;
            double r = remquo(data[i], data[i+1], &q);
            data[i] = r;
            quotients[i] = q;
        }
        """,
        f"probe.{suffix}",
    )
    assert "cl_khr_fp64" in code
    assert "double r = remquo(data[i]," in code and ", &q)" in code
    assert "quotients[i] = q;" in code


def test_hlsl_vector_rsqrt_keeps_the_vector_overload(tmp_path):
    code = translate(
        tmp_path,
        """
        RWStructuredBuffer<float2> data : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID) {
            data[id.x] = rsqrt(data[id.x]);
        }
        """,
        "probe.hlsl",
    )
    assert "data[id.x] = rsqrt(data[id.x]);" in code


def test_payload_width_determines_nan_precision(tmp_path):
    code = _math(
        tmp_path,
        """
        vec2 pair = nan(uvec2(1u, 2u));
        double wide = nan(uint64(123u));
        o[0] = float(wide) + pair.y;
    """,
    )
    assert "float2 pair = nan(" in code and "double wide = nan(" in code
    assert "cl_khr_fp64" in code


@pytest.mark.parametrize(
    "body,reason",
    (
        ("o[0] = native_sin(1, 2);", "takes 1"),
        ("o[0] = half_exp(7);", "floating-point input"),
        ("o[0] = float(half_exp(double(7)));", "32-bit floating-point"),
        ("o[0] = native_divide(1.0, vec2(1.0));", "matching second operand"),
        ("o[0] = pown(1.0, 2.0);", "matching second operand"),
        ("o[0] = rootn(vec2(1.0), 2).x;", "matching second operand"),
        ("o[0] = nan(-1);", "unsigned"),
        ("o[0] = sincos(o[1], 3.0);", "not assignable"),
        ("o[0] = lgamma_r(o[1], o[2]);", "parameter's type"),
        ("int q; o[0] = remquo(o[1], 7, q);", "matching second operand"),
        ("float q; o[0] = remquo(o[1], o[2], q);", "parameter's type"),
        ("int q; vec2 x = remquo(vec2(1.0), vec2(2.0), q);", "parameter's type"),
    ),
)
def test_invalid_math_overloads_are_refused(tmp_path, body, reason):
    with pytest.raises(OpenCLLoweringRefused, match=reason):
        _math(tmp_path, body)


@pytest.mark.parametrize(
    "target,call", (("opencl", "native_unknown"), ("directx", "native_sin"))
)
def test_only_known_opencl_calls_reach_the_opencl_emitter(tmp_path, target, call):
    path = tmp_path / "probe.cgl"
    path.write_text(_shader(f"o[0] = {call}(o[0]);"), encoding="utf-8")
    with pytest.raises(UndeclaredFunctionError, match=call):
        crosstl.translate(str(path), backend=target, format_output=False)


def test_user_function_takes_precedence_over_the_library(tmp_path):
    code = translate(
        tmp_path,
        _shader("o[0] = native_sin(o[1]);", "float native_sin(float x) { return -x; }"),
        "probe.cgl",
    )
    assert "cgl_native_sin(o[1])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_full_range_double_trig_uses_separately_rounded_helpers(tmp_path, suffix):
    code = translate(
        tmp_path,
        """
        extern "C" __global__ void wave(const double* xs, double* out) {
            unsigned int i = threadIdx.x;
            double x = xs[i];
            double s;
            double c;
            sincos(x, &s, &c);
            out[i] = s + c + sin(x) + cos(x);
        }
        """,
        f"wave.{suffix}",
    )
    helpers, kernel = code.split("__kernel void wave(")
    assert (
        "double cgl_rule_libm64_sin(double x) { #pragma OPENCL FP_CONTRACT OFF"
        in helpers
    )
    assert (
        "double3 cgl_rule_libm64_rem_pio2(double x) { #pragma OPENCL FP_CONTRACT OFF"
        in helpers
    )
    assert "FP_CONTRACT" not in kernel
    for operation in ("sin", "cos"):
        assert kernel.count(f"cgl_rule_libm64_{operation}(x)") == 2
    assert "(float)" not in kernel


@pytest.mark.parametrize("strict", [False, True])
def test_opencl_native_binary64_calls_are_independent_of_the_libm_rule(
    tmp_path, strict
):
    extra = " + __cgl_libm_sin(x)" if strict else ""
    code = _math(
        tmp_path,
        f"double x = double(o[0]); o[1] = float(sin(x) + cos(x) + exp(x){extra});",
    )
    kernel = code.split("__kernel")[-1]
    assert "sin(x) + cos(x)" in kernel and "exp(x)" in kernel
    assert ("cgl_rule_libm64_sin(x)" in kernel) is strict
    assert ("FP_CONTRACT" in code) is strict
