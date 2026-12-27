"""WebGL output reads run-time elements of texture arrays, which GLSL ES 3.00 indexes with constants only."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.semantics.glsl_es_block_arrays import BlockArrayIndexError

SOURCE = """
Texture2D textures[3] : register(t0); Texture2DArray<float> layers[2] : register(t4);
SamplerState state : register(s0); uint which; int other;
static const int FIRST = 1;
float4 shade(Texture2D t, float2 uv) {{ return t.Sample(state, uv) * 2; }}
float4 main(float4 p : SV_Position, float2 uv : TEXCOORD0) : SV_Target {{
    float4 c = 0;
    {body}
    return c;
}}
"""


def translate(tmp_path, body):
    path = tmp_path / "probe.hlsl"
    path.write_text(SOURCE.format(body=body))
    return checked(tmp_path, path)


def checked(tmp_path, path, target="webgl"):
    code = crosstl.translate(str(path), backend=target, format_output=False)
    validator = shutil.which("glslangValidator")
    if validator:
        shader = tmp_path / "probe.frag"
        shader.write_text(code)
        result = subprocess.run(
            [validator, str(shader)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + code
    return re.sub(r"\s+", " ", code)


def test_an_accumulating_loop_calls_a_selecting_function(tmp_path):
    code = translate(
        tmp_path, "for (int k = 0; k < 3; k++) c += textures[k].Sample(state, uv);"
    )
    assert "vec4 cgl_select_textures(int element, vec2 a2) {" in code
    assert "if ((element == 2)) { return texture(textures[2], a2); }" in code
    assert "} return texture(textures[0], a2); }" in code
    assert "c += cgl_select_textures(int(k), uv);" in code


@pytest.mark.parametrize(
    "body",
    [
        "if (textures[which].Sample(state, uv).x > 0.5) c.x = 1;",
        "c = textures[which].Sample(state, uv) + textures[other].Sample(state, uv.yx);",
        "c = other > 0 ? textures[other].SampleLevel(state, uv, 1.0) : c;",
        "c += textures[which].Load(int3(1, 2, 0));",
        "c += textures[which].SampleLevel(state, uv, 0.0, int2(1, -1));",
        "c += layers[other].Sample(state, float3(uv, 1));",
        "c.xy *= textures[which].SampleGrad(state, uv, ddx(uv), ddy(uv)).xy;",
        "c += shade(textures[which], uv);",
    ],
)
def test_other_places_select_too(tmp_path, body):
    code = translate(tmp_path, body)
    assert re.search(r"cgl_select_(textures|layers)\(int\((which|other)\)", code)


def test_equal_calls_share_a_function(tmp_path):
    body = "c += textures[which].Sample(state, uv); c -= textures[other].Sample(state, uv.yx);"
    code = translate(tmp_path, body)
    assert code.count("vec4 cgl_select_textures(int element, vec2 a2) {") == 1
    assert "cgl_select_textures_2" not in code


def test_constant_elements_stay_in_place(tmp_path):
    code = translate(
        tmp_path,
        "c += textures[FIRST].Sample(state, uv) + textures[FIRST + 1].Sample(state, uv);",
    )
    assert "cgl_select" not in code


def test_a_single_call_keeps_its_switch_with_labels_of_the_selector_type(tmp_path):
    code = translate(tmp_path, "c = textures[which].Sample(state, uv);")
    assert "cgl_select" not in code
    assert (
        "switch (which) { case 0u: c = texture(textures[0], uv); break; case 1u:"
        in code
    )
    code = translate(tmp_path, "c = textures[other].Sample(state, uv);")
    assert "switch (other) { case 0: c = texture(textures[0], uv);" in code


def test_an_array_of_arrays_of_textures_has_one_dimension(tmp_path):
    path = tmp_path / "grid.hlsl"
    path.write_text(SOURCE.format(body="c = grid[other][which].Sample(state, uv);"))
    path.write_text("Texture2D grid[2][3];\n" + path.read_text())
    code = checked(tmp_path, path)
    assert "uniform sampler2D grid[6];" in code
    assert "((int(other) * 3) + int(which))" in code


@pytest.mark.parametrize(
    "body",
    [
        "c = textures[which].Sample(states[other], uv);",
        "c += textures[which].Sample(states[other], uv);",
        "for (int k = 0; k < 3; k++) c += textures[k].Sample(states[k & 1], uv);",
    ],
)
def test_a_texture_and_a_sampler_both_chosen_at_run_time(tmp_path, body):
    path = tmp_path / "pairs.hlsl"
    path.write_text("SamplerState states[2];\n" + SOURCE.format(body=body))
    code = checked(tmp_path, path)
    assert "uniform sampler2D textures_states[6];" in code
    assert "][" not in code


BLOCKS = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(binding = 0) uniform A { vec4 tint; } many[];
layout(binding = 1) uniform B { vec4 tint; } four[];
layout(binding = 2) uniform C { vec4 tint; } one;
layout(location = 0) flat in uint i;
layout(location = 0) out vec4 color;
void main() { color = many[nonuniformEXT(i)].tint + four[i & 3u].tint + one.tint; }
"""


@pytest.mark.parametrize("target", ("webgl", "gles"))
def test_an_unsized_array_of_uniform_blocks_gets_a_size(tmp_path, target):
    path = tmp_path / "blocks.frag"
    path.write_text(BLOCKS)
    code = checked(tmp_path, path, target)
    # Twelve uniform blocks for each stage, less the four whose index has a range and the single one.
    assert "} many[7];" in code
    assert "} four[4];" in code
    assert "return many[6].tint;" in code
    if target == "gles":
        # A Vulkan array has one binding, an OpenGL one a binding point for each element: none of them overlap.
        found = re.findall(r"binding = (\d+)\) uniform (\w)", code)
        starts = {name: int(start) for start, name in found}
        spans = [("A", 7), ("B", 4), ("C", 1)]
        points = [starts[n] + k for n, count in spans for k in range(count)]
        assert len(set(points)) == 12


def test_two_unsized_arrays_with_any_index_stay_refused(tmp_path):
    path = tmp_path / "blocks.frag"
    path.write_text(BLOCKS.replace("i & 3u", "nonuniformEXT(i + 1u)"))
    with pytest.raises(BlockArrayIndexError, match="without a size"):
        crosstl.translate(str(path), backend="webgl")
