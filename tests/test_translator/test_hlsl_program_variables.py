"""HLSL declarations of CrossGL's module-scope uniforms with a binding and of module variables that functions write."""

import re

import pytest

import crosstl
from tests.test_translator.test_nested_member_placement_registers import (
    _run_hlsl_on_vulkan,
)
from tools.coverage import validators


def translate(tmp_path, source, target="directx", suffix="cgl"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def flat(code):
    return re.sub(r"\s+", " ", code)


def accepted(code):
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log


WGSL = """
struct Inner { a: f32, b: vec3<f32> }
struct Params { a: f32, b: vec3<f32>, c: f32, d: f32, g: vec2<f32>, n: array<Inner, 2> }
@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(1) @binding(3) var<uniform> params: Params;
@compute @workgroup_size(1) fn main() {
    o[0] = params.a + params.b.z * 2.0 + params.c * 4.0 + params.g.y * 8.0 + params.n[1].b.x * 16.0;
}
"""


def test_a_bound_uniform_structure_is_a_constant_buffer_with_its_register(tmp_path):
    code = translate(tmp_path, WGSL, suffix="wgsl")
    assert re.search(r"cbuffer \w+ : register\(b3, space1\)", code), code
    accepted(code)
    # WGSL's offsets: a 0, b 16, c 28, d 32, g 40, n 48 with a 32-byte stride and b at 16.
    values = {0: 1.0, 24: 2.0, 28: 3.0, 44: 5.0, 96: 7.0}
    code = code.replace("(b3, space1)", "(b3)")
    result = _run_hlsl_on_vulkan(tmp_path, code, values)
    assert result == 1.0 + 4.0 + 12.0 + 40.0 + 112.0


@pytest.mark.parametrize(
    "declaration, read, wanted",
    [
        ("float u @binding(4)", "u", "cbuffer u_block : register(b4) { float u; }"),
        ("vec4 u @set(2) @binding(1)", "u.y", "cbuffer u_block : register(b1, space2)"),
        ("vec4 u[3] @binding(1)", "u[1].x", "{ float4 u[3]; }"),
        ("mat4 u @binding(1)", "u[1].x", "{ float4x4 u; }"),
    ],
)
def test_bound_uniform_values_are_constant_buffers(tmp_path, declaration, read, wanted):
    code = translate(
        tmp_path,
        f"""shader P {{ uniform {declaration}; RWStructuredBuffer<float> o @binding(0);
        compute {{ @numthreads(1, 1, 1) void main() {{ o[0] = {read}; }} }} }}""",
    )
    assert wanted in flat(code), code
    accepted(code)


def test_opaque_and_unbound_uniforms_keep_their_declaration(tmp_path):
    code = translate(
        tmp_path,
        """shader P {
        uniform sampler2D image @binding(2); uniform float loose; RWStructuredBuffer<float> o @binding(0);
        compute { @numthreads(1, 1, 1) void main() { o[0] = loose + texelFetch(image, ivec2(0), 0).x; } } }""",
    )
    assert "register(t2)" in code, code
    assert "cbuffer" not in code and "\nfloat loose;" in code
    accepted(code)


def test_written_module_variables_are_static(tmp_path):
    code = translate(
        tmp_path,
        """shader P {
        struct State { float a; vec2 b; };
        float counter; State state; int steps[2]; vec3 filled; float shadowed; float host;
        RWStructuredBuffer<float> o @binding(0);
        void fill(out vec3 value) { value = vec3(4.0); }
        void bump() { counter += 1.0; state.b.y = 2.0; steps[1]++; fill(filled); }
        compute { @numthreads(1, 1, 1) void main() {
            float shadowed = 1.0; shadowed += 1.0; bump();
            o[0] = counter + state.b.y + float(steps[1]) + filled.z + shadowed + host; } } }""",
    )
    for declaration in (
        "float counter;",
        "State state;",
        "int steps[2];",
        "float3 filled;",
    ):
        assert f"\nstatic {declaration}" in code, code
    # The entry's own local hides one, and nothing writes the other, which the host may set.
    assert "\nfloat shadowed;" in code and "\nfloat host;" in code
    accepted(code)
