"""WGSL output of ldexp whose exponent is a float, unsigned, or a scalar next to a vector value.

WGSL declares only ``ldexp(T, i32)`` and ``ldexp(vecN<T>, vecN<i32>)`` (WGSL section 17.5). HLSL's ldexp takes a float
exponent and means ``x * 2^e``, which GLSL, Metal and SPIR-V output already write as a product with ``exp2``.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.codegen.wgsl_codegen import WGSLCodeGen
from crosstl.translator.refusals import WGSLRefusal

SHADER = """shader Exponents {{
    RWStructuredBuffer<float> values @register(u0);
    RWStructuredBuffer<int> exponents @register(u1);
    {function}
    compute {{
        @numthreads(64, 1, 1)
        void main(uint i @gl_GlobalInvocationID) {{
            float x = values[i];
            vec3 v = vec3(x, 2.0, 3.0);
            float f = x;
            int e = exponents[i];
            ivec3 e3 = ivec3(e);
            uint u = uint(e);
            uvec3 u3 = uvec3(u);
            {statement}
        }}
    }}
}}"""

HLSL_SOURCE = """RWStructuredBuffer<float> values : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    float e;
    float m = frexp(values[id.x], e);
    values[id.x] = ldexp(m, e);
}
"""


TEXTURE_SOURCE = """Texture2D<float4> image : register(t0);
RWStructuredBuffer<float> values : register(u0);
[numthreads(64, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    float e = values[id.x];
    values[id.x] = ldexp(image.Load(int3(id.xy, 0)), e).x;
}
"""


def _wgsl(statement, tmp_path, function=""):
    source = SHADER.format(statement=statement, function=function)
    code = WGSLCodeGen().generate(parse(source))
    _check_wgsl(code, tmp_path)
    return code


def _check_wgsl(code, tmp_path):
    if shutil.which("naga"):
        (tmp_path / "unit.wgsl").write_text(code, encoding="utf-8")
        result = subprocess.run(
            ["naga", "unit.wgsl"], capture_output=True, text=True, cwd=tmp_path
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize(
    "call, expected",
    [
        ("ldexp(x, f)", "(x * exp2(f))"),
        ("ldexp(x, 2.5)", "(x * exp2(2.5))"),
        ("ldexp(v, f).y", "(v * exp2(f)).y"),
        ("ldexp(v, v).y", "(v * exp2(v)).y"),
        ("ldexp(x, u)", "ldexp(x, i32(u))"),
        ("ldexp(v, u3).y", "ldexp(v, vec3<i32>(u3)).y"),
        ("ldexp(v, e).y", "ldexp(v, vec3<i32>(e)).y"),
        ("ldexp(v, u).y", "ldexp(v, vec3<i32>(i32(u))).y"),
        ("ldexp(v, 2).y", "ldexp(v, vec3<i32>(2)).y"),
    ],
)
def test_exponent_takes_the_type_wgsl_declares(call, expected, tmp_path):
    assert f"values[i] = {expected};" in _wgsl(f"values[i] = {call};", tmp_path)


def test_float_exponent_is_lowered_for_a_frexp_value(tmp_path):
    code = _wgsl("values[i] = ldexp(frexp(x, f), f);", tmp_path)

    assert "(crosstl_frexp_f32_f32(x, &f) * exp2(f))" in code


def test_float_exponent_is_lowered_for_a_texture_load(tmp_path):
    source = tmp_path / "texel.hlsl"
    source.write_text(TEXTURE_SOURCE, encoding="utf-8")

    code = crosstl.translate(str(source), backend="wgsl")

    assert "(textureLoad(image, id.xy, 0) * exp2(e)).x" in code
    _check_wgsl(code, tmp_path)


@pytest.mark.parametrize("call", ["ldexp(x, e)", "ldexp(x, 3)", "ldexp(v, e3).y"])
def test_wgsl_typed_calls_are_written_natively(call, tmp_path):
    assert f"values[i] = {call};" in _wgsl(f"values[i] = {call};", tmp_path)


def test_result_has_the_type_of_the_value(tmp_path):
    code = _wgsl("values[i] = ldexp(x, e) * e;", tmp_path)

    assert "(ldexp(x, e) * f32(e))" in code


def test_hlsl_frexp_exponent_round_trips_through_ldexp(tmp_path):
    source = tmp_path / "exponents.hlsl"
    source.write_text(HLSL_SOURCE, encoding="utf-8")

    code = crosstl.translate(str(source), backend="wgsl")

    assert "(m * exp2(e))" in code
    _check_wgsl(code, tmp_path)


def test_mismatched_component_counts_are_refused(tmp_path):
    with pytest.raises(WGSLRefusal, match="2-component exponent"):
        _wgsl("values[i] = ldexp(v, vec2(f)).y;", tmp_path)


def test_a_user_function_named_ldexp_is_called_unchanged(tmp_path):
    function = "float ldexp(float x, float e) { return x + e; }"
    code = _wgsl("values[i] = ldexp(x, f);", tmp_path, function)

    assert "exp2" not in code
