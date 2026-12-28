"""Initializer lists whose inner braces are left out, or that give a structure fewer values than it has members.

HLSL lets ``P p = {1.0, 2.0, 3.0}`` fill ``struct P { float a; float2 b; }``. The
cases ``h_brace_lists`` and ``m_brace_lists`` in ``tests/conformance`` compare the values; the tests here check the
text and compile it with the tools that are installed.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

HLSL = """
RWStructuredBuffer<float> r : register(u0);
struct P { float a; float2 b; };
struct S { P p[2]; int n; };
P known(float x) { P p = (P)0; p.a = x; return p; }
GLOBALS
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    float x = r[id.x];
    BODY
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
struct P { float a; float2 b; };
struct S { P p[2]; int n; };
struct Counted { static constexpr constant int limit = 4; float a; float2 b; };
P make(float x) { return {x, 2.0, x}; }
kernel void probe(device float* r [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    float x = r[i];
    BODY
}
"""
# The commands that check each target's output, run where their tool is installed.
CHECKS = {
    "wgsl": [["naga", "out.wgsl"]],
    "opengl": [["glslangValidator", "-S", "comp", "out.opengl"]],
    "directx": [["dxc", "-T", "cs_6_6", "-Vd", "-E", "CSMain", "out.directx"]],
    "slang": [
        ["slangc", "out.slang", "-target", "spirv", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.2", "out.spv"],
    ],
    "vulkan": [
        ["spirv-as", "out.vulkan", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.2", "out.spv"],
    ],
    "mojo": [["mojo", "build", "--emit", "object", "-o", "out.o", "out.mojo"]],
}
VEC2 = "SIMD[DType.float32, 2]"


def installed(program):
    # Perl's Mojolicious installs another program called mojo.
    return validators.command("mojo") if program == "mojo" else shutil.which(program)


def translate(tmp_path, body, target, source=HLSL, module=""):
    path = tmp_path / ("probe.hlsl" if source is HLSL else "probe.metal")
    path.write_text(
        source.replace("BODY", body).replace("GLOBALS", module), encoding="utf-8"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    commands = CHECKS.get(target, [])
    if all(installed(command[0]) for command in commands):
        (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
        for command in commands:
            done = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True, timeout=120
            )
            assert done.returncode == 0, done.stdout + done.stderr + code
    return " ".join(code.split())


@pytest.mark.parametrize(
    "target, value",
    [
        ("opengl", "P p = P(x, vec2(2.0, 3.0));"),
        ("wgsl", "var p: P = P(x, vec2<f32>(2.0, 3.0));"),
        ("directx", "p.b = float2(2.0, 3.0);"),
        ("slang", "P p = {x, float2(2.0, 3.0)};"),
        ("cuda", "P p = {x, make_float2(2.0f, 3.0f)};"),
        ("hip", "P p = {x, make_float2(2.0f, 3.0f)};"),
        ("rust", "let p: P = P::new(x, Vec2::new(2.0, 3.0));"),
        ("mojo", f"var p: P = P(x, {VEC2}(2.0, 3.0))"),
        ("metal", "P p = {x, float2(2.0, 3.0)};"),
    ],
)
def test_a_vector_member_takes_its_components(tmp_path, target, value):
    body = "P p = {x, 2.0, 3.0}; r[0] = p.b.y;"
    assert value in translate(tmp_path, body, target)


@pytest.mark.parametrize(
    "values",
    [
        "x, 2.0, 3.0, 4.0, 5.0, x, 7",
        "{x, 2.0, 3.0, 4.0, 5.0, x}, 7",
        "{{x, 2.0, 3.0}, {4.0, 5.0, x}}, 7",
        "{x, float2(2.0, 3.0), 4.0, {5.0, x}}, 7",
        "{x, 2.0}, {3.0, 4.0}, float3(5.0, x, 7.0)",
    ],
)
def test_hlsl_ignores_the_inner_braces(tmp_path, values):
    body = f"S s = {{{values}}}; r[0] = s.p[1].b.y + s.n;"
    code = translate(tmp_path, body, "opengl")
    first, second = "P(x, vec2(2.0, 3.0))", "P(4.0, vec2(5.0, x))"
    assert f"S s = S(P[2]({first}, {second}), " in code
    translate(tmp_path, body, "wgsl")
    translate(tmp_path, body, "vulkan")


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan", "wgsl"])
def test_module_constants(tmp_path, target):
    module = "static const S T = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7};"
    translate(tmp_path, "r[0] = T.p[1].b.x + x;", target, module=module)


def test_metal_vectors_take_one_initializer_inside_aggregates(tmp_path):
    module = "static const S T = {1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7};"
    body = """
    float2 pairs[2] = {x, 2.0, 3.0, x};
    S s = {known(x), 1.0, 2.0, x, 9};
    r[0] = T.p[1].b.y + pairs[1].x + s.p[1].b.y;
    """
    code = translate(tmp_path, body, "metal", module=module)
    assert "T = {{{1.0, float2(2.0, 3.0)}, {4.0, float2(5.0, 6.0)}}, 7};" in code
    assert "pairs[2] = {float2(x, 2.0), float2(3.0, x)};" in code
    assert "s = {{known(x), {1.0, float2(2.0, x)}}, 9};" in code


def test_metal_return_and_vector_composition(tmp_path):
    body = """
    float4 mixed = {float2(x, 2.0), 3.0, 4.0};
    float4 cut = float4{float2(x, 3.0)};
    r[0] = make(x).b.y + mixed.z + cut.w;
    """
    code = translate(tmp_path, body, "metal", source=METAL)
    assert "return {x, float2(2.0, x)};" in code
    assert "mixed = float4(float2(x, 2.0), 3.0, 4.0);" in code
    assert "cut = float4(float2(x, 3.0), 0" in code


@pytest.mark.parametrize("case", ["h_brace_lists", "m_brace_lists"])
def test_metal_brace_list_kernels(tmp_path, case):
    folder = Path(__file__).parents[1] / "conformance" / "cases" / case
    source = next(folder.glob("src.*"))
    shader = tmp_path / "translated.metal"
    code = crosstl.translate(str(source), backend="metal", format_output=False)
    shader.write_text(code, encoding="utf-8")
    assert "float2(2.0, 3.0)" in code
    if (
        shutil.which("xcrun")
        and not subprocess.run(
            ["xcrun", "-sdk", "macosx", "-f", "metal"], capture_output=True
        ).returncode
    ):
        for path in (shader, source) if source.suffix == ".metal" else (shader,):
            subprocess.run(
                ["xcrun", "-sdk", "macosx", "metal", "-c", str(path), "-o", "out.air"],
                cwd=tmp_path,
                check=True,
                timeout=120,
            )


def test_mojo_constructs_structures(tmp_path):
    # Mojo and Rust have no brace lists, so lists with every brace in place become constructor calls as well.
    body = "S s = {{{x, {2.0, 3.0}}, known(x)}, 7}; r[0] = s.p[0].a;"
    code = translate(tmp_path, body, "mojo")
    assert f"StaticTuple[P, 2](P(x, {VEC2}(2.0, 3.0)), known(x)), 7)" in code
    code = translate(tmp_path, body, "rust")
    assert "S::new([P::new(x, Vec2::new(2.0, 3.0)), known(x)], 7)" in code


def test_missing_members_are_zero(tmp_path):
    body = """
    S s = {{{x}, make(x)}};
    P one = {x};
    P p;
    p = {x, 2.0, 3.0};
    float3 v = float3{x};
    float4 w = {p.b, 1.0};
    r[0] = s.p[0].a + one.b.y + v.z + w.w;
    """
    code = translate(tmp_path, body, "opengl", METAL)
    assert "P make(float x) { return P(x, vec2(2.0, x)); }" in code
    assert "S s = S(P[2](P(x, vec2(0.0)), make(x)), 0);" in code
    assert "P one = P(x, vec2(0.0));" in code
    assert "p = P(x, vec2(2.0, 3.0));" in code
    assert "vec3 v = vec3(x, 0.0, 0.0);" in code
    assert "vec4 w = vec4(p.b, 1.0, 0.0);" in code
    for target in ("directx", "slang", "vulkan", "wgsl", "mojo"):
        translate(tmp_path, body, target, METAL)


def test_a_list_of_one_structure_copies_it(tmp_path):
    body = (
        "P p = {x, 2.0, 3.0}; P q = P{p}; P s{make(x)}; P t = {s}; r[0] = q.a + t.b.y;"
    )
    for target in ("directx", "opengl", "vulkan", "wgsl", "mojo"):
        code = translate(tmp_path, body, target, METAL)
        if target == "wgsl":
            assert "var q: P = p;" in code
            assert "var s: P = make(x);" in code
            assert "var t: P = s;" in code


def test_empty_lists_construct_zeros(tmp_path):
    body = """
    P p = {}; S s = S{}; float2 v = {}; float a[3] = {};
    p.a = x; s.n = 3; v.x = x; a[i] = x;
    r[0] = p.b.y + s.p[1].b.x + s.n + v.y + a[1];
    """
    code = translate(tmp_path, body, "mojo", METAL)
    assert f"var p: P = P(0.0, {VEC2}(0.0))" in code
    assert f"var v: {VEC2} = {VEC2}(0.0, 0.0)" in code
    code = translate(tmp_path, body, "rust", METAL)
    assert "let mut p: P = P::new(0.0, Vec2::new(0.0, 0.0));" in code


def test_static_members_take_no_value(tmp_path):
    body = "Counted c = {x, 2.0, 3.0}; r[0] = c.b.y + Counted::limit;"
    code = translate(tmp_path, body, "opengl", METAL)
    assert "Counted c = Counted(x, vec2(2.0, 3.0));" in code


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl"])
def test_too_many_values_are_refused(tmp_path, target):
    with pytest.raises(Exception, match=r"[Ii]nitializ|expect|values"):
        translate(tmp_path, "P p = {x, 2.0, 3.0, 4.0}; r[0] = p.a;", target)


def test_hlsl_keeps_a_matrix_written_as_scalars(tmp_path):
    """The order of the scalars in the matrix is HLSL's, so the list stays; it has more values than ``M`` members."""
    module = "struct M { float a; float2x2 m; };"
    body = "M m = {x, 1.0, 2.0, 3.0, 4.0}; r[0] = m.m[1][0];"
    code = translate(tmp_path, body, "directx", module=module)
    assert "M m = {x, 1.0, 2.0, 3.0, 4.0};" in code
    with pytest.raises(Exception, match="'M' expects at most 5 elements, got 6"):
        translate(tmp_path, body.replace("4.0}", "4.0, x}"), "directx", module=module)


# Vectors of 8- and 16-bit integers, which some targets compute in 32-bit ones.
NARROW_TABLES = """
#include <metal_stdlib>
using namespace metal;
constant ushort4 table[2] = {{1, 2, 3, 4}, {500, 600, 700, 65535}};
struct S { ushort4 a; uchar b[2]; short2 c[2]; };
kernel void run(device const int* a [[buffer(0)]], device int* o [[buffer(1)]]) {
    ushort4 v = {1, 2, 3, 40000};
    o[0] = v[a[0]] + v.w;
    char3 c[2] = {{-1, 2, 3}, {4, -5, 6}};
    o[1] = c[a[0]].x * c[1].y;
    ushort m[2][3] = {{1, 2, 3}, {4, 50000, 6}};
    o[2] = m[a[0]][a[1]] + m[1][2];
    uchar4 w[2] = {};
    w[1].y = 200;
    o[3] = w[a[0]].y + w[0].x;
    ushort2 p = ushort2(a[2], a[3]);
    ushort4 q[2] = {{p, 7, 8}, {9, p, 10}};
    o[4] = q[a[0]].y * 100 + q[0].y;
    S s = {{1, 2, 3, 4}, {250, 6}, {{7, -8}, {9, 10}}};
    o[5] = s.a[a[0]] * 10000 + s.b[a[0]] * 10 + s.c[a[0]].y + s.c[0].y;
    const short2 t[2][2] = {{{1, 2}, {3, 4}}, {{5, 6}, {-7, 8}}};
    o[6] = t[a[0]][1].x * t[1][a[1]].y;
    ushort z = {65535};
    o[7] = z + 1;
    o[8] = table[a[0]].w;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_brace_lists_of_narrow_vectors_keep_their_values(tmp_path, target):
    buffers = [("i", [1, 1, 20, 30]), ("i", [0] * 9)]
    assert kernel_values(tmp_path, NARROW_TABLES, target, buffers, 1)[1] == [
        40002,
        -20,
        50006,
        200,
        2030,
        20062,
        -56,
        65536,
        65535,
    ]
