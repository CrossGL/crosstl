"""Implicit vector conversions of HLSL and Slang sources are written out for targets that have none."""

import re

import pytest

import crosstl
from tools.coverage import validators

TARGETS = ["cuda", "hip", "opencl", "rust", "mojo"]
VALUES = """
int4 a = p[0];
int4 b = p[1];
float f = o[0].x;
float4 x = a / b;
x = f > 0 ? a : b;
b += x;
a *= f;
int i = 7;
i *= 0.5;
int3 k = a.xyz * f;
float2 y = a.xy / int2(2, 3);
float4 e[2] = { a, b };
o[1] = widen(a) + narrow(x) + x + e[1] + float4(k, i) + float4(y, y);
o[2] = a * b;
o[3] = i;
"""
CALLS = """
int4 a = p[0];
float4 x = o[0];
int i = a.x;
o[1] = min(a, x) + dot(a, x) + dot(a, a) + max(i, 0.5) + lerp(a, x, 0.5) + pow(2, x) + atan2(x, i) + length(a.xyz);
"""
SCALARS = """
float f = o[0].x;
float4 x = f;
x = -1;
uint4 u = -1;
int3 k = f;
float3 v = 0.5;
v = k;
o[1] = spread(f) + x + float4(v, k.x);
o[2] = float4(u.xy, k.yz);
"""


def program(body):
    return f"""
RWStructuredBuffer<float4> o : register(u0);
RWStructuredBuffer<int4> p : register(u1);
float4 widen(float4 v) {{ return v; }}
int4 narrow(float4 v) {{ return v; }}
float4 spread(float v) {{ return v; }}
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
{body}
}}
"""


def translate(tmp_path, source, backend):
    path = tmp_path / "conversions.hlsl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "body", [VALUES, CALLS, SCALARS], ids=["values", "calls", "scalars"]
)
def test_output_compiles(tmp_path, target, body):
    generated = translate(tmp_path, program(body), target)
    if validators.missing(target):
        pytest.skip(f"no {target} compiler")
    verdict = validators.validate(target, generated, "compute")
    assert verdict.accepted, verdict.log


def test_an_integer_division_is_converted_afterwards(tmp_path):
    source = program("int4 a = p[0]; float4 x = a / p[1]; o[1] = x;")
    generated = translate(tmp_path, source, "opencl")
    assert re.search(r"float4 x = .*convert_float4\(\(a / p\[1\]", generated), generated


def test_a_compound_assignment_computes_in_the_common_type(tmp_path):
    source = program(
        "int i = p[0].x; i *= 0.5; int2 k = p[0].xy; k *= 0.5; p[1].xyz = int3(i, k);"
    )
    generated = translate(tmp_path, source, "mojo")
    assert "i *= 0.5" not in generated
    assert re.search(r"i = \(?\(?Int32\(", generated)
    assert "k *= 0.5" not in generated


@pytest.mark.parametrize("target", ["metal", "wgsl"])
def test_a_float_factor_of_an_integer_vector_keeps_its_fraction(tmp_path, target):
    source = program("int2 k = p[0].xy; k *= 0.5; k *= o[0].x; p[1].xy = k;")
    generated = translate(tmp_path, source, target)
    assert "k *=" not in generated
    assert "k * 0.5" in generated.replace("vec2<f32>(k)", "k").replace("float2(k)", "k")


def test_values_of_one_type_stay_as_written(tmp_path):
    source = program("float4 x = o[0]; x *= 2; o[1] = x * x + 1;")
    generated = translate(tmp_path, source, "mojo").split("# Compute Shader")[1]
    assert "cast[" not in generated


def test_integer_dot_of_hlsl_stays_integer(tmp_path):
    source = program("int4 a = p[0]; p[1].x = dot(a, a);")
    generated = translate(tmp_path, source, "cuda")
    assert "cgl_int4_dot(a, a)" in generated


def test_a_depth_comparison_is_one_value(tmp_path):
    source = """
Texture2D<float> t : register(t0);
SamplerComparisonState s : register(s0);
float4 main(float2 uv : TEXCOORD0, float z : TEXCOORD1) : SV_Target
{
    return t.SampleCmp(s, uv, z) + t.SampleCmpLevelZero(s, uv, 0.25);
}
"""
    generated = translate(tmp_path, source, "rust")
    assert "Vec4::new(__cgl_vec_arg_0, " in generated
    if not validators.missing("rust"):
        verdict = validators.validate("rust", generated, "fragment")
        assert verdict.accepted, verdict.log
