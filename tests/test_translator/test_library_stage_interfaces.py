"""Files with several entry points for a stage, where the host chooses which of them run together."""

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.refusals import CrossGLRefusal

SHADOWS = """
struct Surface { float4 position : SV_Position; float2 uv : TEXCOORD0; float3 normal : NORMAL; };
struct Depth { float4 position : SV_Position; };
Surface VSMesh(float3 at : POSITION, float3 normal : NORMAL) {
    Surface o;
    o.position = float4(at, 1); o.uv = at.xy; o.normal = normal;
    return o;
}
Depth VSShadow(float3 at : POSITION) { Depth o; o.position = float4(at, 1); return o; }
float4 PSMesh(Surface i) : SV_Target { return float4(i.normal, i.uv.x); }
"""
DEPTH = "float4 PSDepth(Depth i) : SV_Target { return i.position.zzzz; }\n"


def _translate(tmp_path, source, target):
    path = tmp_path / "library.hlsl"
    path.write_text(source)
    return crosstl.translate_artifacts(str(path), target, format_output=False)


@pytest.mark.parametrize(
    "target", ("metal", "directx", "opengl", "vulkan", "wgsl", "slang")
)
@pytest.mark.parametrize("source", (SHADOWS, SHADOWS + DEPTH))
def test_a_vertex_shader_need_not_feed_each_fragment_shader(tmp_path, target, source):
    artifacts = _translate(tmp_path, source, target)
    # A GLSL file has one entry point.
    expected = source.count(" VS") + source.count(" PS")
    assert len(artifacts) == (expected if target == "opengl" else 1)


def test_a_pair_of_shaders_has_to_match(tmp_path):
    start = SHADOWS.index("Surface VSMesh(")
    alone = SHADOWS[:start] + SHADOWS[SHADOWS.index("Depth VSShadow(") :]
    with pytest.raises(CrossGLRefusal, match="Missing cross-stage interface output"):
        _translate(tmp_path, alone, "metal")


@pytest.mark.parametrize("first", (True, False))
def test_each_interface_is_checked(first):
    wrong = """
        vertex {
            layout(location = 0) out vec2 a;
            layout(location = 0) out vec2 b;
            @stage_entry void depth() { a = vec2(0.0); b = vec2(1.0); }
        }
    """
    right = """
        vertex {
            layout(location = 0) out vec2 uv;
            @stage_entry void surface() { uv = vec2(0.0); }
        }
    """
    stages = wrong + right if first else right + wrong
    source = """shader Library {
        STAGES
        fragment {
            layout(location = 0) in vec2 uv;
            @stage_entry void shade() {}
        }
    }""".replace("STAGES", stages)
    with pytest.raises(CrossGLRefusal, match="Duplicate output stage interface"):
        Parser(Lexer(source).tokens).parse()
    Parser(Lexer(source.replace("0) out vec2 b", "1) out vec2 b")).tokens).parse()
