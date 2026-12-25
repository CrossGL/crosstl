"""A numeric uniform with a set and a binding is bound there in SPIR-V and Slang."""

import re

import crosstl

SOURCE = """@group(0) @binding(0) var<storage, read_write> o: array<f32>;
@group(1) @binding(3) var<uniform> scale: f32;
@group(1) @binding(4) var<uniform> rows: array<vec4f, 3>;
@compute @workgroup_size(1) fn main() { o[0] = scale * rows[2].y; }
"""


def _translate(tmp_path, target):
    path = tmp_path / "uniforms.wgsl"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(str(path), backend=target)


def test_spirv_keeps_the_set_and_the_binding(tmp_path):
    assembly = _translate(tmp_path, "vulkan")
    sets = dict(re.findall(r"OpDecorate %(\w+) DescriptorSet (\d+)", assembly))
    bindings = dict(re.findall(r"OpDecorate %(\w+) Binding (\d+)", assembly))
    places = {(sets[name], binding) for name, binding in bindings.items()}
    assert places == {("0", "0"), ("1", "3"), ("1", "4")}


def test_slang_keeps_the_set_and_the_binding(tmp_path):
    slang = _translate(tmp_path, "slang")
    assert "[[vk::binding(3, 1)]] cbuffer scale_block" in slang
    assert "[[vk::binding(4, 1)]] cbuffer rows_block" in slang
    assert "uniform float" not in slang
