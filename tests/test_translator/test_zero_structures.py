"""Structures that are zero, or hold their members' default values, as values inside expressions."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import parse
from crosstl.translator.semantics.zero_structures import shorten_zero_structures
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

METAL = """
#include <metal_stdlib>
using namespace metal;
struct Inner { float a[3]; int2 b; };
struct Whole { float a; int2 b; Inner in[2]; float2x2 m; bool f; };
struct Plain { float a; int2 b; };
struct Empty { };
float sum(Whole s) {
    return s.a + s.b.y + s.in[1].a[2] + s.in[0].b.x + s.m[1][1] + (s.f ? 1.0 : 0.0) + 1.0;
}
float plain(Plain s) { return s.a + s.b.y + 1.0; }
int none(Empty t) { return 4; }
Whole whole() { return {}; }
Plain made() { return Plain(); }
kernel void probe(device float* results [[buffer(0)]]) {
    Whole s = Whole();
    Whole t;
    t.a = 5.0;
    t = Whole{};
    Empty e = Empty();
    Plain p = Plain();
    Plain q = Plain{};
    results[0] = sum(s);
    results[1] = sum(t) + sum(whole());
    results[2] = sum(Whole()) + sum({}) + sum(Whole{});
    results[3] = none(e) + none(Empty()) + none({});
    results[4] = plain(p) + plain(q) + plain(Plain()) + plain({}) + plain(made());
}
"""

DEFAULTS = """
#include <metal_stdlib>
using namespace metal;
struct S { int a = 3; float b; };
struct W { int n; S s; };
int use(S s) { return s.a + int(s.b); }
int with(int q, S s = {}) { return s.a + q; }
S made() { return {}; }
kernel void probe(device float* results [[buffer(0)]]) {
    S t{5, 6};
    t = {};
    W w = W();
    results[0] = t.a;
    results[1] = use({});
    results[2] = use({4});
    results[3] = made().a;
    results[4] = with(2);
    results[5] = with(2, {});
    results[6] = w.s.a + W{1}.s.a;
}
"""

HLSL = """
struct Inner { float a[3]; int2 b; };
struct S { float a; int2 b; Inner i[2]; };
RWStructuredBuffer<float> results : register(u0);
float use(S s) { return s.a + s.b.x + s.i[1].a[2] + 1.0; }
S make() { return (S)0; }
[numthreads(1, 1, 1)] void main() {
    S s = (S)0;
    S t;
    t.a = 2.0;
    t = (S)0;
    results[0] = s.a + use((S)0) + use(make());
    results[1] = use(t);
}
"""

PROGRAMS = {
    "metal": (METAL, ".metal", [1, 2, 3, 12, 5]),
    "defaults": (DEFAULTS, ".metal", [3, 3, 4, 3, 5, 5, 6]),
    "hlsl": (HLSL, ".hlsl", [2, 1]),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_structures_hold_their_initial_values(tmp_path, name, target):
    source, suffix, expected = PROGRAMS[name]
    filled = ("f", [9.0] * len(expected))
    (values,) = kernel_values(tmp_path, source, target, [filled], 1, suffix)
    assert list(values) == expected


def test_metal_writes_the_zero_of_an_array_member_as_a_list(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="metal")
    # ``Inner[2](0)`` is no expression of C++.
    assert "Whole{float(0), int2(0), {}, float2x2(0), false}" in code
    assert "[2](0)" not in code


@pytest.mark.parametrize("target", ["metal", "cuda", "rust"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_other_languages_accept_the_values(tmp_path, name, target):
    source, suffix, _expected = PROGRAMS[name]
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target)
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log + code


def test_mojo_calls_the_constructor(tmp_path):
    path = tmp_path / "shader.metal"
    path.write_text(METAL)
    code = crosstl.translate(str(path), backend="mojo")
    assert "var q: Plain = Plain(0.0, " in code
    assert "return Plain(0.0, " in code
    assert "StaticTuple[Float32, 0]()" not in code


def test_opencl_writes_a_compound_literal(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL)
    code = crosstl.translate(str(path), backend="opencl")
    assert "use_(((S){0}))" in code


def _shortened(value, declarations=""):
    program = parse(f"""
shader Probe {{
    struct Inner {{ float a[2]; }}
    struct Array {{ float a; Inner i; }}
    struct Plain {{ float a; ivec2 b; }}
    {declarations}
    float first(Array s) {{ return s.a; }}
    float second(Plain s) {{ return s.a; }}
    compute {{ void main() {{ float x = {value}; }} }}
}}
""")
    return shorten_zero_structures(program, "vulkan")


@pytest.mark.parametrize(
    "value, count",
    [
        ("first(Array(0.0, Inner(float[2](0.0, 0.0))))", 2),
        ("first(Array(float(0), Inner(float[2](0))))", 2),
        ("first({})", 1),
        ("second({})", 1),
        ("second(Plain {})", 1),
        ("second(Plain(0.0, ivec2(0)))", 0),
        ("first(Array(0.0, Inner(float[2](0.0, 1.0))))", 0),
        ("first(Array(-0.0, Inner(float[2](0.0, 0.0))))", 1),
    ],
)
def test_only_zero_structures_are_shortened(value, count):
    assert _shortened(value) == count


def test_a_function_named_like_a_structure_is_called():
    declarations = "Array Array(float a, Inner i) { Array s; s.a = 1.0; return s; }"
    assert _shortened("first(Array(0.0, Inner(float[2](0.0, 0.0))))", declarations) == 1


INTERFACE = """
shader S {
  struct V { vec4 position @gl_Position; vec3 normal; vec3 colours[2]; float weights[3]; int n; };
  V make() { return V(); }
  vertex {
    V main(uint id @gl_VertexID) {
      V v = START;
      v.normal = vec3(1.0);
      return v;
    }
  }
}
"""


@pytest.mark.parametrize("start", ["V()", "make()"])
def test_the_zero_of_a_stage_output_has_a_value_for_each_member(tmp_path, start):
    """GLSL and Metal output have no structure ``V`` with its arrays: the members are stage variables."""
    path = tmp_path / "shader.cgl"
    path.write_text(INTERFACE.replace("START", start))
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    zeros = "float4(0.0), float3(0.0), float3(0.0), float3(0.0), 0.0, 0.0, 0.0, 0"
    assert f"V{{{zeros}}}" in metal


@pytest.mark.parametrize("target", ["opengl", "webgl"])
@pytest.mark.parametrize("start", ["V()", "make()"])
def test_a_zero_stage_output_is_glsl(tmp_path, start, target):
    path = tmp_path / "shader.cgl"
    path.write_text(INTERFACE.replace("START", start))
    glsl = crosstl.translate(str(path), backend=target, format_output=False)
    if start == "V()":
        assert "V v" not in glsl
        assert " = vec3[2](vec3(0.0), vec3(0.0));" in glsl
    if shutil.which("glslangValidator"):
        shader = tmp_path / "shader.vert"
        shader.write_text(glsl)
        ran = subprocess.run(["glslangValidator", str(shader)], capture_output=True)
        assert ran.returncode == 0, ran.stdout.decode() + glsl
