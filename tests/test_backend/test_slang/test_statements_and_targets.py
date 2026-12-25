"""Slang's static locals, target switches, dropped values, attribute spellings and the products of its glsl module.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main() '

PROGRAMS = {
    "static_locals": (
        """RWStructuredBuffer<int> o;
int next() { static int n = 3; static const int k[2] = { 4, 5 }; n += k[n & 1]; return n; }
"""
        + MAIN
        + """{ o[0] = next(); o[1] = next(); { static int n; n++; o[2] = n; }
    for (int i = 0; i < 3; i++) { static int q = 0; q += i; o[3] = q; } }""",
        [8, 12, 1, 3],
    ),
    "dropped_values": (
        """RWStructuredBuffer<int> o;
int f(int a) { o[a] = a + 5; return a; }
"""
        + MAIN
        + "{ (void)f(1); (void)(f(2) + 1); o[8] > 3 ? f(3) : f(4); int2(f(5), 2).x; }",
        [0, 6, 7, 0, 9, 10],
    ),
    "matrix_products_of_the_glsl_module": (
        "import glsl; RWStructuredBuffer<int> o;" + MAIN + """{
    float2x2 m = float2x2(1, 2, 3, 4), n = float2x2(5, 6, 7, 8); float2 v = float2(1, 2);
    float2x2 p = m * n; float2 a = m * v, b = v * m; m *= n; v *= n;
    o[0] = int(p[0][1]); o[1] = int(a.x); o[2] = int(b.x); o[3] = int(m[1][0]); o[4] = int(v.x);
}""",
        [34, 7, 5, 31, 17],
    ),
    "half_matrices": (
        "RWStructuredBuffer<int> o;" + MAIN + """{
    half2x3 m = half2x3(1, 2, 3, 4, 5, 6); half2 v = mul(m, half3(1, 0, 2)); half2x2 s = half2x2(1, 2, 3, 4);
    o[0] = int(m[1][2]); o[1] = int(v.y); o[2] = int(s[0][1]); o[3] = int(mul(half2(1, 0), s).y);
}""",
        [6, 16, 2, 2],
    ),
}


@pytest.mark.parametrize("name", PROGRAMS)
@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_programs_give_slangs_values(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    found = _results(tmp_path, target, source, ".slang", [[0] * 64])
    assert found[0][: len(expected)] == expected


def _written(tmp_path, source, target):
    path = tmp_path / "program.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


SWITCH = """RWStructuredBuffer<int> o;
int pick() { __target_switch { case hlsl: return 7041; case glsl: case spirv_1_3: return 7042; case metal: return 7043;%s } }
""" + MAIN + "{ o[0] = pick(); }"


@pytest.mark.parametrize(
    "target, value",
    [("hlsl", 7041), ("opengl", 7042), ("vulkan", 7042), ("metal", 7043)],
)
def test_a_target_switch_takes_the_arm_of_the_target(tmp_path, target, value):
    code = _written(tmp_path, SWITCH % " default: return 7044;", target)
    assert [number for number in (7041, 7042, 7043, 7044) if str(number) in code] == [
        value
    ]


@pytest.mark.parametrize("target", ["crossgl", "wgsl", "rust"])
def test_other_targets_take_the_default_arm(tmp_path, target):
    assert "7044" in _written(tmp_path, SWITCH % " default: return 7044;", target)
    with pytest.raises(ValueError, match="__target_switch has no arm for"):
        _written(tmp_path, SWITCH % "", target)


def test_an_arm_of_target_instructions_falls_back_to_the_default(tmp_path):
    source = """RWStructuredBuffer<int> o;
int pick() { __target_switch { case spirv: return spirv_asm { result: $$int = OpUndef; }; default: return 7044; } }
""" + MAIN + "{ o[0] = pick(); }"
    assert "7044" in _written(tmp_path, source, "vulkan")


def test_attributes_without_a_comma_and_with_the_short_names(tmp_path):
    code = _written(
        tmp_path,
        """struct S { float x; }; [[push_constant]] S pc; RWStructuredBuffer<float> o;
[shader("compute") numthreads(4, 2, 1)] void main(uint3 t : SV_DispatchThreadID) { o[t.x] = pc.x; }""",
        "vulkan",
    )
    assert "LocalSize 4 2 1" in code
    assert "OpVariable %" in code and " PushConstant" in code


def test_constant_buffers_and_generic_uniforms_take_slangs_bindings(tmp_path):
    code = _written(
        tmp_path,
        """struct P<T> { T a; }; RWStructuredBuffer<float> o; ConstantBuffer<float4> c; uniform P<float> p;
uniform Tuple<int, float> t;"""
        + MAIN
        + "{ o[0] = c.x + p.a + t._1; }",
        "crossgl",
    )
    assert "o @vk_binding(1, 0)" in code
    assert "c @vk_binding(2, 0)" in code
    assert "cbuffer GlobalParams @vk_binding(0, 0)" in code
