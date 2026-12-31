"""HLSL registers with a register space in Metal's argument tables and in GLSL's descriptor sets."""

import re

import pytest

import crosstl
from tools.coverage import validators

BUFFERS = """cbuffer A : register(b0{none}) {{ uint a; }}; cbuffer B : register(b0, space1) {{ uint b; }};
StructuredBuffer<uint> t : register(t0{none}); StructuredBuffer<uint> t1 : register(t0, space1);
RWStructuredBuffer<uint> u : register(u0{none}); RWByteAddressBuffer u1 : register(u0, space1);
[numthreads(1, 1, 1)] void main() {{ u[0] = a + b + t[0] + t1[0]; u1.Store(0, u[0]); }}"""

IMAGES = """Texture2D<float4> colour : register(t0, space2); Texture2D<float4> normal : register(t1, space2);
SamplerState smooth : register(s0, space2); cbuffer M : register(b0, space2) { float4 tint; };
RWStructuredBuffer<float4> o : register(u0);
[numthreads(1, 1, 1)] void main() {
    o[0] = colour.SampleLevel(smooth, 0.5, 0) + normal.SampleLevel(smooth, 0.5, 0) * tint;
}"""


def _translated(tmp_path, source, target):
    path = tmp_path / "spaces.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("none", ["", ", space0"], ids=["no-space", "space0"])
def test_metal_numbers_the_registers_of_each_space_apart(tmp_path, none):
    code = _translated(tmp_path, BUFFERS.format(none=none), "metal")
    numbers = {
        name.lower(): int(number)
        for name, number in re.findall(r"[&*] ?(\w+) \[\[buffer\((\d+)\)\]\]", code)
    }
    # Space 0 first, in the order b, t, u, and then space 1 in the same order.
    assert numbers == {"a": 0, "t": 1, "u": 2, "b": 3, "t1": 4, "u1": 5}


@pytest.mark.parametrize("none", ["", ", space0"], ids=["no-space", "space0"])
def test_opengl_numbers_the_registers_of_each_space_apart(tmp_path, none):
    code = _translated(tmp_path, BUFFERS.format(none=none), "opengl")
    first = re.findall(r"CROSSGL_BINDING\(1, (\d+), (\d+)\)", code)
    assert sorted(int(vulkan) for vulkan, _ in first) == [0, 1, 2]
    if validators.missing("glsl"):
        pytest.skip("no GLSL compiler")
    result = validators.validate("glsl", code, "compute")
    assert result.accepted, f"{result.log}\n{code}"


def test_textures_samplers_and_buffers_of_one_space(tmp_path):
    code = _translated(tmp_path, IMAGES, "opengl")
    numbers = dict(
        reversed(match)
        for match in re.findall(
            r"CROSSGL_BINDING\(2, (\d+), \d+\)\) uniform (?:texture2D )?(\w+)", code
        )
        if match[1] != "sampler2D"
    )
    assert numbers == {"M": "0", "colour": "1", "normal": "2"}
    assert "layout(set = 2, binding = 3) uniform sampler smooth_;" in code
    if validators.missing("glsl"):
        pytest.skip("no GLSL compiler")
    result = validators.validate("glsl", code, "compute")
    assert result.accepted, f"{result.log}\n{code}"


def test_two_resources_at_one_register_of_a_space_stay_refused(tmp_path):
    source = """StructuredBuffer<uint> a : register(t3, space1); StructuredBuffer<uint> b : register(t3, space1);
RWStructuredBuffer<uint> o : register(u0);
[numthreads(1, 1, 1)] void main() { o[0] = a[0] + b[0]; }"""
    with pytest.raises(ValueError):
        _translated(tmp_path, source, "opengl")
