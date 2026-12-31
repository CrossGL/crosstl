"""Metal output of unsized sampler and buffer arrays that an index without a bound reaches."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)


def _shader(resources, body, function=""):
    return f"""shader main {{
    struct V {{ vec4 p; float w; }};
    {resources}
    {function}
    fragment {{
        vec4 main(@flat int i @location(0)) @location(0) {{ {body} }}
    }}
}}
"""


def _translate(tmp_path, source, suffix="cgl"):
    path = tmp_path / f"arrays.{suffix}"
    path.write_text(source, encoding="utf-8")
    metal = crosstl.translate(str(path), "metal")
    _compile(tmp_path, metal)
    return " ".join(metal.replace(" *", "* ").split())


def _compile(tmp_path, metal):
    xcrun = shutil.which("xcrun")
    if xcrun is None:
        return
    path = tmp_path / "out.metal"
    path.write_text(metal, encoding="utf-8")
    command = [xcrun, "-sdk", "macosx", "metal", "-std=metal3.0", "-c", str(path)]
    result = subprocess.run(
        [*command, "-o", str(tmp_path / "out.air")],
        capture_output=True,
        text=True,
        check=False,
    )
    if "unable to find utility" not in result.stderr:
        assert result.returncode == 0, result.stderr


def test_samplers(tmp_path):
    metal = _translate(
        tmp_path,
        _shader(
            "texture2D tex[] @binding(0); sampler samplers[] @binding(1);",
            "return texture(tex[i], samplers[nonuniformEXT(i)], vec2(0.5));",
        ),
    )

    assert "struct samplers_slot { sampler sampler_state; };" in metal
    assert "const device samplers_slot* samplers [[buffer(" in metal
    assert "tex[i].texture.sample(samplers[i].sampler_state, float2(0.5))" in metal


def test_a_bound_texture_cannot_hide_the_sampler_slot_type(tmp_path):
    metal = _translate(
        tmp_path,
        _shader(
            "texture2D states_slot; sampler states[];",
            "return texture(states_slot, states[i], vec2(0.5));",
        ),
    )
    assert "struct states_slot2 { sampler sampler_state; };" in metal
    assert "texture2d<float> states_slot [[texture(" in metal
    assert "const device states_slot2* states [[buffer(" in metal


def test_read_only_buffers(tmp_path):
    metal = _translate(
        tmp_path,
        _shader(
            "StructuredBuffer<V> items[] @binding(2);",
            "return items[i][3].p + buffer_load(items[i + 1], 4).w;",
        ),
    )

    assert "struct items_slot { const device V* elements; };" in metal
    assert "const device items_slot* items [[buffer(2)]]" in metal
    assert "items[i].elements[3].p + items[i + 1].elements[4].w" in metal


@pytest.mark.parametrize(
    ("resource", "read", "element"),
    [
        ("StructuredBuffer", "buffer_load(items[add(i)], 3)", 3),
        ("ConstantBuffer", "items[add(i)]", 0),
    ],
)
def test_helper_names_do_not_hide_the_array_at_its_call(
    tmp_path, resource, read, element
):
    metal = _translate(
        tmp_path,
        _shader(
            f"{resource}<V> items[] @binding(2);",
            f"return {read}.p;",
            """int add(int items) {
                int items_1 = 2;
                { int items = 3; items_1 += items; }
                return items + items_1;
            }""",
        ),
    )
    assert "const device items_slot* items [[buffer(2)]]" in metal
    assert "int add(int items_2)" in metal
    assert "int items_3 = 3; items_1 += items_3;" in metal
    assert "return items_2 + items_1;" in metal
    assert f"return items[add(i)].elements[{element}].p;" in metal


def test_after_a_nested_local_the_write_goes_to_the_buffer_array(tmp_path):
    metal = _translate(
        tmp_path,
        """RWStructuredBuffer<uint> items[] : register(u2);
        float4 main(nointerpolation int i : TEXCOORD0) : SV_Target {
            uint old = items[i][0];
            { uint items = old; old += items; }
            items[i][1] = old;
            return float4(float(items[i][1]), 0.0f, 0.0f, 0.0f);
        }""",
        "hlsl",
    )
    assert "device items_slot* items [[buffer(2)]]" in metal
    assert "uint old = items[i].elements[0];" in metal
    assert "uint items_1 = old; old += items_1;" in metal
    assert "items[i].elements[1] = old;" in metal


def test_written_buffers(tmp_path):
    metal = _translate(
        tmp_path,
        _shader(
            "RWStructuredBuffer<uint> items[] @binding(0);",
            "items[items[i][0]][1] += 2u; return vec4(float(items[i][1]));",
        ),
    )

    assert "struct items_slot { device uint* elements; };" in metal
    assert "device items_slot* items [[buffer(0)]]" in metal
    assert "items[items[i].elements[0]].elements[1] += 2u;" in metal


def test_glsl_buffer_blocks(tmp_path):
    metal = _translate(
        tmp_path,
        """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) buffer Model { vec4 pos; vec4 color; } models[];
layout(location = 0) flat in int i;
layout(location = 0) out vec4 color;
void main() { color = models[nonuniformEXT(i)].pos + models[i].color; }
""",
        "frag",
    )

    assert "device Model* elements;" in metal
    assert "models[input.i].elements[0].pos" in metal
    assert "models[input.i].elements[0].color" in metal


def test_a_bounded_index_keeps_the_sized_array(tmp_path):
    metal = _translate(
        tmp_path,
        _shader(
            "texture2D tex @binding(0); sampler samplers[] @binding(0);",
            "return texture(tex, samplers[i & 3], vec2(0.5));",
        ),
    )

    assert "array<sampler, 4> samplers [[sampler(0)]]" in metal


@pytest.mark.parametrize(
    ("resources", "body", "function"),
    [
        (
            "RWStructuredBuffer<uint> items[] @binding(0);",
            "return vec4(float(first(items, i)));",
            "uint first(RWStructuredBuffer<uint> b[], int k) { return b[k][0]; }",
        ),
        (
            "coherent RWStructuredBuffer<uint> items[] @binding(0);",
            "return vec4(float(items[i][0]));",
            "",
        ),
        (
            "RWStructuredBuffer<uint> items[] @binding(0);",
            "return vec4(float(first(items, i)));",
            """uint first(RWStructuredBuffer<uint> b[], int k) {
                { int items = k; k = items; }
                return b[k][0];
            }""",
        ),
    ],
    ids=["passed-whole", "coherent", "passed-whole-with-shadow"],
)
def test_other_uses_are_refused(tmp_path, resources, body, function):
    with pytest.raises(ResourceArrayIndexUnboundedError, match="declare the array"):
        _translate(tmp_path, _shader(resources, body, function))
