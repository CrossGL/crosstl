"""Rust output of constructs that other languages' sources bring: attachments, literals, labels and shifts."""

import re

import pytest

import crosstl


def translate(tmp_path, source, suffix, target="rust"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "suffix, source",
    [
        (
            ".hlsl",
            """struct Targets { float4 color : SV_Target0; float4 extra : SV_Target1; };
Targets PSMain(float2 uv : TEXCOORD0) { Targets t; t.color = uv.xyxy; t.extra = uv.yxyx; return t; }""",
        ),
        (
            ".frag",
            """#version 450
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 color;
layout(location = 1) out vec4 extra;
void main() { color = uv.xyxy; extra = uv.yxyx; }""",
        ),
    ],
)
def test_each_render_target_keeps_its_location(tmp_path, suffix, source):
    code = translate(tmp_path, source, suffix)
    outputs = dict(re.findall(r"location = (\d)\)\] (\w+): &mut Vec4", code))
    assert sorted(outputs) == ["0", "1"]
    assert "color" in outputs["0"] and "extra" in outputs["1"]


COMPUTE = """
shader Literals {{
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<uint> u @binding(0);
        RWStructuredBuffer<int> s @binding(1);
        void main() {{
            {body}
        }}
    }}
}}
"""


def test_a_literal_past_the_int_range_takes_the_type_of_its_place(tmp_path):
    body = "uint a = 4294967295; uvec2 b = uvec2(a, 2147483648); u[0] = a + b.y;"
    code = translate(tmp_path, COMPUTE.format(body=body), ".cgl")
    assert "4294967295u32" in code and "2147483648u32" in code
    assert "i64" not in code


def test_switch_labels_are_values_of_the_subject_type(tmp_path):
    body = """switch (u[0]) { case 4294967295: u[1] = 1u; break; case 3: u[1] = 2u; break; default: break; }
            switch (s[0]) { case -1: u[2] = 1u; break; default: break; }"""
    code = translate(tmp_path, COMPUTE.format(body=body), ".cgl")
    labels = re.findall(r"(\S+) => \{", code)
    assert labels == ["4294967295", "3", "_", "-1", "_"]


def test_a_vector_shift_names_the_type_of_its_literal_count(tmp_path):
    body = "ivec2 v = ivec2(s[0], s[1]); v = (v & (v ^ ivec2(3, 5))) >> 31; s[0] = v.x + v.y;"
    code = translate(tmp_path, COMPUTE.format(body=body), ".cgl")
    assert ">> 31i32" in code


def test_atomic_sub_is_a_subtraction(tmp_path):
    source = """@group(0) @binding(0) var<storage, read_write> total: array<atomic<i32>>;
@compute @workgroup_size(1) fn main(@builtin(global_invocation_id) id: vec3<u32>) { _ = atomicSub(&total[id.x], 3); }
"""
    assert "atomic_i_sub" in translate(tmp_path, source, ".wgsl")


@pytest.mark.parametrize(
    "texture, coordinate, spelling",
    [
        ("Texture1DArray", "uv.x", r"\.x\)"),
        ("Texture2DArray", "uv.xy", r"\.truncate\(\)\)"),
        ("TextureCubeArray", "uv.xyz", r"\.truncate\(\)\)"),
    ],
)
def test_the_level_of_an_array_texture_is_queried_without_the_layer(
    tmp_path, texture, coordinate, spelling
):
    source = f"""{texture}<float4> t : register(t0);
SamplerState s : register(s0);
float4 PSMain(float4 uv : TEXCOORD0) : SV_Target {{ return t.CalculateLevelOfDetail(s, {coordinate}); }}
"""
    code = translate(tmp_path, source, ".hlsl")
    assert re.search(r"query_lod\(.*" + spelling, code)
