"""Texels of HLSL's writable textures that are assigned inside expressions or passed to ``out`` parameters."""

import pytest

import crosstl
from tools.coverage import validators

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "slang": "slang",
    "vulkan": "spirv",
    "wgsl": "wgsl",
}

HEADER = """
RWTexture2D<float4> t : register(u0);
RWTexture2D<int> n : register(u1);
RWStructuredBuffer<float4> o : register(u2);
RWTexture2D<float2> many[3] : register(u3);
void bump(inout float4 a, float k) { a = a * k; }
int give(int s, out int a) { a = s + 1; return s * 2; }
void both(inout float2 a, out uint c) { a.x += 1; c = uint(a.y); }
int over(inout int a) { return a++; }
int over(inout float4 a) { a.x += 1; return 3; }
"""

BODIES = {
    "assignment": "float4 x; x = t[p] = float4(1, 2, 3, 4); o[0] = x;",
    "conversion": "int m = (n[p] = 7.9); float4 x = t[p] = 2; o[0] = x + m;",
    "component": (
        "float w = t[p].y += 3; float2 v = t[p].zx = 5; o[0] = float4(v, w, 0);"
    ),
    "compound": "if ((n[p] -= 1) > 3) { o[0] = 1; }",
    "step": (
        "float4 y = t[p]++; float4 z = ++t[p]; int k = n[p]-- + 1; o[0] = y + z + k;"
    ),
    "statement": "t[p]++; --n[p]; t[p].z--;",
    "inout": "bump(t[p], 0.5);",
    "out": "int g = give(3, n[p]); o[0] = g;",
    "array of textures": "both(many[1][p], n[p]);",
    "coordinate once": (
        "int i = 0; t[uint2(i++, 0)] += 2; t[uint2(i++, 0)].xz = 4; o[0] = i;"
    ),
    "overloads": "int g = over(n[p]) + over(t[p]); o[0] = g;",
    "loop": "for (uint i = 0; i < 4; n[p] += 2, i++) { } while (n[p]-- > 0) { }",
}


def _translate(tmp_path, body, target, header=HEADER):
    path = tmp_path / "program.hlsl"
    path.write_text(
        f"{header}[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {{\n"
        f"    uint2 p = id.xy;\n    {body}\n}}\n"
    )
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("name", BODIES)
def test_texels_are_used_like_variables(tmp_path, name, target):
    code = _translate(tmp_path, BODIES[name], target)
    language = TARGETS[target]
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log


def _function(code, name):
    start = code.index(f" {name}(uvec2 texel_position")
    return " ".join(code[start : code.index("\n    }", start)].split())


def test_the_value_of_an_assignment_is_the_value_that_was_stored(tmp_path):
    code = _translate(tmp_path, BODIES["conversion"], "cgl")
    assert _function(code, "texel_assign") == (
        "texel_assign(uvec2 texel_position, float texel_value) { int texel_new = int(texel_value); "
        "imageStore(n, texel_position, ivec4(texel_new, 0, 0, 1)); return texel_new;"
    )
    assert "x = texel_assign_2(p, 2);" in code


def test_a_postfix_step_gives_the_texel_before_it(tmp_path):
    code = _translate(tmp_path, "int k = n[p]--; int m = --n[p]; o[0] = k + m;", "cgl")
    assert _function(code, "texel_step").endswith(
        "int texel_new = imageLoad(n, texel_position).x; int texel_old = texel_new; texel_new -= 1; "
        "imageStore(n, texel_position, ivec4(texel_new, 0, 0, 1)); return texel_old;"
    )
    assert _function(code, "texel_step_2").endswith("return texel_new;")


def test_a_coordinate_with_an_effect_is_evaluated_once(tmp_path):
    code = _translate(tmp_path, BODIES["coordinate once"], "cgl")
    assert code.count("i++") == 2


def test_a_texture_parameter_is_passed_on(tmp_path):
    header = (
        HEADER
        + "void inner(RWTexture2D<float4> u, uint2 q) { float4 x = u[q] = 1; bump(u[q], 2); o[7] = x; }\n"
    )
    code = _translate(tmp_path, "inner(t, p);", "cgl", header)
    assert "x = texel_assign(u, q, 1);" in code
    assert "bump_texels(u, q, 2);" in code
    for target, language in TARGETS.items():
        code = _translate(tmp_path, "inner(t, p);", target, header)
        if validators.available(language):
            verdict = validators.validate(language, code, "compute")
            assert verdict.accepted, (target, verdict.log)


@pytest.mark.parametrize("target", [target for target in TARGETS if target != "wgsl"])
def test_texels_of_a_buffer_are_used_like_variables(tmp_path, target):
    header = HEADER + "RWBuffer<uint> b : register(u6);\n"
    code = _translate(
        tmp_path,
        "both(many[1][p], b[2]); uint k = b[p.x]++; b[k] = b[1] = 3u;",
        target,
        header,
    )
    if validators.available(TARGETS[target]):
        verdict = validators.validate(TARGETS[target], code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("resource", ["RWTexture2D", "RWBuffer"])
def test_a_compare_store_is_a_compare_exchange_without_its_result(tmp_path, resource):
    place = "p" if resource == "RWTexture2D" else "p.x"
    code = _translate(
        tmp_path,
        f"InterlockedCompareStore(c[{place}], 3u, 9u);",
        "cgl",
        f"{resource}<uint> c : register(u0);\n",
    )
    assert f"imageAtomicCompSwap(c, {place}, 3u, 9u);" in code


def test_a_narrow_texel_is_read_with_its_status(tmp_path):
    code = _translate(
        tmp_path,
        "uint s; int2 v = c.Load(p, s); r[0] = v.x + v.y + (CheckAccessFullyMapped(s) ? 1 : 0);",
        "directx",
        "RWTexture2D<int2> c : register(u0); RWStructuredBuffer<int> r : register(u1);\n",
    )
    assert "int4(c.Load(p, crosstl_residency_status_0), 0, 1)" in code
    if validators.available("hlsl"):
        verdict = validators.validate("hlsl", code, "compute")
        assert verdict.accepted, verdict.log
