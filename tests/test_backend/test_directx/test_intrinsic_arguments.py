"""HLSL's implicit conversions in intrinsic calls, and the result types of its bit intrinsics."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
RWStructuredBuffer<float> values : register(u0);

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = values[id.x];
    int i = (int)x;
    uint u = (uint)x;
    float3 v = float3(x, 1, 2);
    bool2 flags = bool2(x > 1, x > 2);
    double d = x;
    float r = BODY;
    values[id.x] = r;
}
"""

CONVERSIONS = {
    "lerp(1, x, 0.25)": "mix(1.0, x, 0.25)",
    "lerp(i, u, 0.5)": "mix(float(i), float(u), 0.5)",
    "pow(2, i)": "pow(2.0, float(i))",
    "sin(i)": "sin(float(i))",
    "fmod(i, 2)": "fmod(float(i), 2.0)",
    "max(i, 2.5)": "max(float(i), 2.5)",
    "max(i, u)": "max(uint(i), u)",
    "saturate(i - 1)": "clamp(float(i - 1), 0.0, 1.0)",
    "dot(v, 1)": "dot(v, vec3(1))",
    "dot(1, int3(v))": "dot(ivec3(1), ivec3(v))",
    "dot(flags, 1)": "dot(ivec2(flags), ivec2(1))",
    "dot(lerp(0, 1, v), v)": "dot(mix(vec3(0), vec3(1), v), v)",
    "distance(v, 0)": "distance(v, vec3(0))",
    "(float)max(d, 1)": "max(d, 1.0)",
    "(float)v": "float(v.x)",
    "(float)(v * 2)": "float((v * 2).x)",
    "sign(x) / 2": "int(sign(x)) / 2",
    "countbits(u) - 5": "uint(bitCount(u)) - 5",
    "firstbithigh(i)": "uint(findMSB(i))",
    "asfloat(asint(x))": "intBitsToFloat(floatBitsToInt(x))",
    "asfloat(asuint(x) ^ 0x80000000u)": (
        "uintBitsToFloat(floatBitsToUint(x) ^ 2147483648u)"
    ),
    "asint(asuint(x))": "int(floatBitsToUint(x))",
    "round(i)": "roundEven(float(i))",
    "select(v > 1, 1, x).x": "select(vec3(x), vec3(1), v > 1).x",
    "select(or(flags, flags.yx), i, 2).x": (
        "select(ivec2(2), ivec2(i), or(flags, flags.yx)).x"
    ),
    "select(i > 2, 3u, -1)": "select(uint(-1), 3u, i > 2)",
    "select(flags, false, flags.yx).y ? 1 : 2": (
        "select(flags.yx, bvec2(false), flags).y ? 1 : 2"
    ),
    "select(v, 1.0, 2.0).z": "select(vec3(2.0), vec3(1.0), bvec3(v)).z",
    "asuint(x * 2)": "floatBitsToUint(x * 2)",
}

UNCHANGED = {
    "lerp(x, 1.0, 0.5)": "mix(x, 1.0, 0.5)",
    "min(v, 1.0).x": "min(v, 1.0).x",
    "clamp(i, 0, 5)": "clamp(i, 0, 5)",
    "max(u, 1)": "max(u, 1)",
    "sign(x) * 0.5": "sign(x) * 0.5",
    "sign(x) / 2.0": "sign(x) / 2.0",
    "(float)i": "float(i)",
    "and(flags, true).x ? 1 : 2": "and(flags, true).x ? 1 : 2",
    "select(x > 1, v, v.yzx).x": "select(v.yzx, v, x > 1).x",
}


def _write(tmp_path, body):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE.replace("BODY", body))
    return str(path)


def _crossgl(tmp_path, body):
    return crosstl.translate(_write(tmp_path, body), backend="cgl", format_output=False)


@pytest.mark.parametrize("body", CONVERSIONS)
def test_implicit_conversions_are_written_out(tmp_path, body):
    assert CONVERSIONS[body] in _crossgl(tmp_path, body)


@pytest.mark.parametrize("body", UNCHANGED)
def test_matching_operands_keep_their_spelling(tmp_path, body):
    assert f"float r = {UNCHANGED[body]};" in _crossgl(tmp_path, body)


def test_a_function_named_like_an_intrinsic_keeps_its_arguments(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text("""
        float step(int a, float b) { return a + b; }
        RWStructuredBuffer<float> values : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID)
        {
            values[0] = step(1, values[1]);
        }
        """)
    text = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "(1, values[1])" in text


@pytest.mark.parametrize("body", [*CONVERSIONS, *UNCHANGED])
def test_converted_calls_compile_for_opengl(tmp_path, body):
    glslang = shutil.which("glslangValidator")
    if glslang is None:
        pytest.skip("glslangValidator is not installed")
    text = crosstl.translate(
        _write(tmp_path, body), backend="opengl", format_output=False
    )
    output = tmp_path / "shader.comp"
    output.write_text(text)
    result = subprocess.run(
        [glslang, "-S", "comp", str(output)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + text


@pytest.mark.parametrize("body", [*CONVERSIONS, *UNCHANGED])
def test_converted_calls_validate_for_spirv(tmp_path, body):
    text = crosstl.translate(
        _write(tmp_path, body), backend="vulkan", format_output=False
    )
    assert "OpEntryPoint GLCompute" in text


def test_a_sum_with_a_float_intrinsic_stays_a_float(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text("""
        RWStructuredBuffer<float> values : register(u0);
        [numthreads(1, 1, 1)]
        void main(uint3 id : SV_DispatchThreadID)
        {
            float x = values[0];
            uint u = id.x;
            values[0] = log10(x) + u;
            values[1] = ldexp(x, 2) + u;
            values[2] = fmod(x, 3) + u;
            values[3] = smoothstep(0, 9, x) + u;
            values[4] = distance(float2(x, 1), 1) + u;
            values[5] = f16tof32(u) + u;
            values[6] = step(1, x) + u;
        }
        """)
    text = crosstl.translate(str(path), backend="directx", format_output=False)
    assert text.count("+ __crossgl_uint_to_float1(u))") == 7
