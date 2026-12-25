"""WebGL output reads run-time elements of texture arrays, which GLSL ES 3.00 indexes with constants only."""

import re
import shutil
import subprocess

import pytest

import crosstl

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
    code = crosstl.translate(str(path), backend="webgl", format_output=False)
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
