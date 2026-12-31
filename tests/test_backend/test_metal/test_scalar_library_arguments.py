"""Scalars beside vectors in calls of Metal library functions convert to the vector's element type first."""

import math
import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void k(device half4 *c [[buffer(0)]], device float *n [[buffer(1)]], device int *m [[buffer(2)]],
              uint i [[thread_position_in_grid]]) {
    half3 h = c[i].xyz;
    float f = n[i];
    int j = m[i];
    float3 v = float3(h);
    int3 p = int3(v);
    uint3 u = uint3(p);
    RESULT r = CALL;
    c[i] = half4(half3(r), h.x);
}
"""


def imported(tmp_path, call, result="half3", helper=""):
    path = tmp_path / "k.metal"
    path.write_text(
        SOURCE.replace("CALL", call)
        .replace("RESULT", result)
        .replace("kernel void", helper + "kernel void")
    )
    text = re.sub(r"\s+", " ", crosstl.translate(str(path), backend="cgl"))
    return re.search(r" r = (.*?); buffer_store", text).group(1)


@pytest.mark.parametrize(
    ("call", "expected"),
    [
        ("min(h, f)", "min(h, float16(f))"),
        ("metal::max(f, h)", "max(float16(f), h)"),
        ("clamp(h, 0.1, 1.0)", "clamp(h, float16(0.1), 1.0)"),
        ("mix(h, h, f)", "mix(h, h, float16(f))"),
        ("fmod(h, f)", "fmod(h, float16(f))"),
        ("step(f, h)", "step(float16(f), h)"),
        ("smoothstep(0.0, f, h)", "smoothstep(0.0, float16(f), h)"),
        ("refract(h, h, f)", "refract(h, h, float16(f))"),
        ("max(h, j)", "max(h, float16(j))"),
    ],
)
def test_wider_scalars_become_half(tmp_path, call, expected):
    assert imported(tmp_path, call) == expected


@pytest.mark.parametrize(
    ("call", "result", "expected"),
    [
        ("max(p, 1.5f)", "int3", "max(p, int(1.5f))"),
        ("max(u, j)", "uint3", "max(u, uint(j))"),
    ],
)
def test_scalars_become_the_vectors_integers(tmp_path, call, result, expected):
    assert imported(tmp_path, call, result) == expected


@pytest.mark.parametrize(
    ("call", "result"),
    [
        ("max(h, 0.5)", "half3"),
        ("min(h, h.x)", "half3"),
        ("max(v, h.x)", "float3"),
        ("max(v, j)", "float3"),
        ("max(u, 1)", "uint3"),
        ("min(v, v)", "float3"),
    ],
)
def test_exact_scalars_stay(tmp_path, call, result):
    assert imported(tmp_path, call, result) == call


def test_a_function_of_the_program_keeps_its_arguments(tmp_path):
    helper = "half3 fdim(half3 a, float b) { return half3(float3(a) * b); } "
    assert "float16(f)" not in imported(tmp_path, "fdim(h, f)", helper=helper)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "metal"])
def test_every_target_rounds_before_comparing(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE.replace("CALL", "min(h, f)").replace("RESULT", "half3"))
    text = re.sub(r"\s+", " ", crosstl.translate(str(path), backend=target))
    assert not re.search(r"min\(h, f\)", text)


# Functions that the other languages have for operands of one shape only. Metal makes a vector of the number.
WIDENED = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float2* o [[buffer(0)]], device const float* n [[buffer(1)]], device int2* w [[buffer(2)]]) {
    float s = n[0];
    float2 v = o[0];
    int m = int(n[1]);
    int2 u = w[0];
    auto deduced = fma(s, v, v);
    o[0] = deduced;
    o[1] = fma(v, s, 0.5f);
    o[2] = atan2(v, s);
    o[3] = copysign(s, v);
    o[4] = fdim(s, v);
    o[5] = max3(s, v, s);
    o[6] = median3(v, s, 0.0f);
    w[0] = mulhi(u, m);
    w[1] = mad24(3, u, u);
    w[2] = rotate(u, 1);
    w[3] = int2(absdiff(3, u));
    w[4] = hadd(u, 3);
    w[5] = subsat(u, m);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_numbers_become_the_vectors_that_a_function_needs(tmp_path, target):
    s, m, v, u = 0.75, 1 << 30, (2.0, -3.0), (12, -(1 << 31))
    buffers = [("f", [*v] + [0.0] * 12), ("f", [s, m]), ("i", [*u] + [0] * 10)]
    floats, _given, integers = kernel_values(tmp_path, WIDENED, target, buffers, 1)
    expected = [s * x + x for x in v] + [x * s + 0.5 for x in v]
    expected += [math.atan2(x, s) for x in v] + [math.copysign(s, x) for x in v]
    expected += [max(s - x, 0.0) for x in v] + [max(s, x) for x in v]
    expected += [sorted((x, s, 0.0))[1] for x in v]
    assert floats == pytest.approx(expected, rel=1e-6)

    def wrapped(value):
        return (value + (1 << 31)) % (1 << 32) - (1 << 31)

    # mad24 is defined for 24-bit operands: the second one of -2^31 is left out.
    expected = [(x * m) >> 32 for x in u] + [48, integers[3]]
    expected += [24, 1]
    expected += [wrapped(abs(3 - x)) for x in u] + [(x + 3) >> 1 for x in u]
    expected += [max(x - m, -(1 << 31)) for x in u]
    assert integers == expected


def test_metal_output_compiles_with_the_vectors(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(WIDENED)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert re.search(r"fma\(float2\(s\), v, v\)", code)
    compile_where_available(tmp_path, code)


def test_a_deduced_half_refraction_is_a_vector_in_opengl(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "kernel void k(device half2* o [[buffer(0)]], device half* p [[buffer(1)]]) {\n"
        "    half2 v = o[0]; half s = p[0]; auto bent = refract(s, v, s); o[1] = bent;\n}\n"
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert re.search(r"vec2 bent = \w+\(refract\(vec2\(s\), v, s\)\)", code)
