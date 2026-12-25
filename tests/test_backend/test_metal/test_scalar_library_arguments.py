"""Scalars beside vectors in calls of Metal library functions convert to the vector's element type first."""

import re

import pytest

import crosstl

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
