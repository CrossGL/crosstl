"""GLSL output rounds the half matrices and the half results of built-ins that it computes in ``float`` storage."""

import re
import shutil
import subprocess

import numpy as np
import pytest

import crosstl
from tests.test_translator.test_narrow_buffer_layout import COUNT, _run

MATRICES = """#include <metal_stdlib>
using namespace metal;
half2x2 scaled(half2x2 m, half s) { return m * s; }
kernel void k(device const float2x2* a [[buffer(0)]], device float2x2* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    half2x2 m = half2x2(a[i]);
    half2x2 n = m; n *= m; n += m;
    half2 v = m * m[1];
    half2x2 p = m; p[1] = v;
    o[5 * i] = float2x2(m); o[5 * i + 1] = float2x2(m * m * m); o[5 * i + 2] = float2x2(n - transpose(m));
    o[5 * i + 3] = float2x2(scaled(m, 0.1h)); o[5 * i + 4] = float2x2(p) + float2x2(determinant(m));
}"""
BUILTINS = """#include <metal_stdlib>
using namespace metal;
kernel void k(device const float4* a [[buffer(0)]], device float4* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    half2 v = half2(a[i].xy), w = half2(a[i].zw);
    o[i] = float4(dot(v, w), mix(v, w, 0.25h), dot(v, v) * w.x);
}"""


def translate(tmp_path, source, suffix, backend="opengl"):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.comp"
        shader.write_text(code)
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return code


def main_body(code):
    return re.sub(r"\s+", " ", code[code.index("void main()") :])


def rounded(value):
    return np.asarray(value, "f4").astype("f2").astype("f4")


def product(left, right):
    """Column-major ``left * right`` of half matrices: each element is a binary32 sum of products, rounded once."""
    return rounded(np.einsum("nkr,nck->ncr", left, right))


def half_dot(left, right):
    return rounded(left[:, 0] * right[:, 0] + left[:, 1] * right[:, 1])


def test_half_matrices_hold_binary16_values(tmp_path):
    values = np.random.default_rng(5).uniform(-2, 2, (COUNT, 2, 2)).astype("f4")
    code = translate(tmp_path, MATRICES, "metal")
    _, output = _run(tmp_path, code, values.ravel(), np.zeros(COUNT * 20, "f4"))
    m = rounded(values)
    transposed = m.transpose(0, 2, 1)
    n = rounded(product(m, m) + m)
    p = m.copy()
    p[:, 1] = rounded(np.einsum("nkr,nk->nr", m, m[:, 1]))
    determinant = rounded(m[:, 0, 0] * m[:, 1, 1] - m[:, 1, 0] * m[:, 0, 1])
    expected = [
        m,
        product(product(m, m), m),
        rounded(n - transposed),
        rounded(m * np.float32(np.float16(0.1))),
        p + determinant[:, None, None] * np.eye(2, dtype="f4"),
    ]
    np.testing.assert_array_equal(
        output.reshape(COUNT, 5, 2, 2), np.stack(expected, axis=1)
    )


def test_half_results_of_builtins_are_rounded(tmp_path):
    values = np.random.default_rng(7).uniform(-2, 2, (COUNT, 4)).astype("f4")
    code = translate(tmp_path, BUILTINS, "metal")
    _, output = _run(tmp_path, code, values.ravel(), np.zeros(COUNT * 4, "f4"))
    v, w = rounded(values[:, :2]), rounded(values[:, 2:])
    mixed = rounded(v * np.float32(0.75) + w * np.float32(0.25))
    expected = [
        half_dot(v, w),
        mixed[:, 0],
        mixed[:, 1],
        rounded(half_dot(v, v) * w[:, 0]),
    ]
    np.testing.assert_array_equal(output.reshape(COUNT, 4), np.stack(expected, axis=1))


@pytest.mark.parametrize("backend", ["opengl", "gles"])
def test_each_half_operation_is_rounded_once(tmp_path, backend):
    body = main_body(translate(tmp_path, MATRICES, "metal", backend))
    assert "n = cgl_half_matrix2x2((n * m));" in body
    assert "vec2 v = crossgl_round_half2(vec2((m * m[1])));" in body
    assert "mat2(cgl_half_matrix2x2((n - transpose(m))))" in body


def test_implicit_conversions_of_hlsl_round(tmp_path):
    source = """
StructuredBuffer<float4> a : register(t0); RWStructuredBuffer<float> o : register(u0);
min16float2x3 g(float2x3 x) { return x; }
[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {
    float2x3 f = float2x3(a[0].xyz, a[1].xyz);
    min16float2x3 m = f; m = g(f); m /= 3;
    min16float2x2 p = mul(m, transpose(m)); p = p * p;
    o[i.x] = p[0][1] + m._m01;
}"""
    code = translate(tmp_path, source, "hlsl")
    assert "return cgl_half_matrix3x2(x);" in code
    body = main_body(code)
    assert "mat3x2 m = cgl_half_matrix3x2(f); m = g(f);" in body
    assert "m = cgl_half_matrix3x2((m / 3" in body
    assert "mat2 p = cgl_half_matrix2x2((m * transpose(m)));" in body
    assert "p = cgl_half_matrix2x2(matrixCompMult(p, p));" in body


def test_float_matrices_are_not_rounded(tmp_path):
    source = MATRICES.replace("half", "float").replace("0.1h", "0.1f")
    assert "cgl_half" not in translate(tmp_path, source, "metal")
    source = MATRICES.replace("float2x2(m * m * m)", "float2x2(m) * a[i]")
    assert "(mat2(m) * a[i])" in main_body(translate(tmp_path, source, "metal"))
