"""HLSL's loose uniforms (``$Globals``) and constants computed from constant buffers, by the values they read."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

WORDS = ("f", [float(value) for value in range(64)])
TARGETS = ["vulkan", "directx", "slang", "wgsl"]

# The declarations, the value of ``o[0]``, and the words of ``$Globals`` it reads. The offsets are DXC's.
PROGRAMS = {
    "every-variable-counts": (
        "float4 first; float unused; float4 last;" " float4 read() { return last; }",
        "read()",
        [8, 9, 10, 11],
    ),
    "read-by-a-static": (
        "float4 pad; float4 tint; static const float4 twice = tint * 2;",
        "twice / 2",
        [4, 5, 6, 7],
    ),
    "read-by-a-method": (
        "float4 pad; float4 tint; struct S { float k; float4 get() { return tint * k; } };",
        "((S)1).get()",
        [4, 5, 6, 7],
    ),
    "registers": (
        "float4 tint : register(c4); float c : register(c6); float e; float2 f; float3 g;",
        "float4(tint.y, c, e, f.y)",
        [17, 24, 25, 27],
    ),
    "behind-the-last-register": (
        "float4 a; float4 tint : register(c4); float2 b; float c : register(c6); float4 d;",
        "float4(a.x, b.y, c, d.x)",
        [28, 33, 24, 36],
    ),
    "matrices": (
        "row_major float2x3 m; float2x3 n;",
        "float4(m[0][1], m[1][0], n[0][1], n[1][0])",
        [1, 4, 12, 9],
    ),
}


def _program(declarations, value):
    return f"""{declarations}
RWStructuredBuffer<float4> o : register(u1);
[numthreads(1, 1, 1)] void main() {{ o[0] = {value}; }}"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("declarations, value, words", PROGRAMS.values(), ids=PROGRAMS)
def test_loose_uniforms_lie_where_dxc_places_them(
    tmp_path, declarations, value, words, target
):
    source = _program(declarations, value)
    buffers = [WORDS, ("f", [0.0] * 4)]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".hlsl")
    assert result[1] == words


CONSTANTS = {
    "constant": ("static const float4 C = a * 2;", "C", [0, 2, 4, 6]),
    "variable": ("static float4 C = a * 2;", "C", [0, 2, 4, 6]),
    "element": ("static const float C = b[1].y;", "C.xxxx", [9] * 4),
    "structure": (
        "static const struct { float4 a, z; } C = { a, b[1] };",
        "C.a + C.z",
        [8, 10, 12, 14],
    ),
    "function": (
        "float4 twice(float4 v) { return v * 2; } static const float4 C = twice(a) + 1;",
        "C",
        [1, 3, 5, 7],
    ),
    "of-another": (
        "static const float4 B = a + 1; static const float4 C = B * B.y;",
        "C",
        [2, 4, 6, 8],
    ),
}


@pytest.mark.parametrize("target", [*TARGETS, "opengl"])
@pytest.mark.parametrize(
    "declarations, value, words", CONSTANTS.values(), ids=CONSTANTS
)
def test_constants_computed_from_a_constant_buffer(
    tmp_path, declarations, value, words, target
):
    source = _program(
        f"cbuffer G : register(b0) {{ float4 a; float4 b[3]; }}; {declarations}", value
    )
    buffers = [WORDS, ("f", [0.0] * 4)]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".hlsl")
    assert result[1] == words


@pytest.mark.parametrize("target", TARGETS)
def test_a_constant_named_like_its_constant_buffer(tmp_path, target):
    # Unreal Engine declares every uniform buffer like this: the buffer and the structure share the name View.
    source = """cbuffer View : register(b0) { float4 View_Size; float4 View_Offset; float View_Exposure; }
static const struct { float4 Size; float4 Offset; float Exposure; } View =
    { View_Size, View_Offset, View_Exposure };
RWStructuredBuffer<float4> o : register(u1);
float4 scaled(float4 v) { return v * View.Exposure; }
[numthreads(1, 1, 1)] void main() { o[0] = scaled(View.Offset) + View.Size; }"""
    buffers = [WORDS, ("f", [0.0] * 4)]
    result = kernel_values(tmp_path, source, target, buffers, 1, suffix=".hlsl")
    assert result[1] == [32, 41, 50, 59]


def _translated(tmp_path, source, target):
    path = tmp_path / "loose.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


def test_direct3d_keeps_registers_and_the_order_of_a_matrix(tmp_path):
    source = _program(
        "float4 tint : register(c4); row_major float2x3 m;", "tint + m[0].xyzz"
    )
    code = _translated(tmp_path, source, "directx")
    assert "float4 tint : register(c4);" in code
    assert "row_major float2x3 m;" in code


def test_metal_places_a_register(tmp_path):
    source = _program("float4 tint : register(c2); float e;", "tint + e")
    code = _translated(tmp_path, source, "metal")
    assert "char _pad0[32];\n    packed_float4 tint;\n    float e;" in code
