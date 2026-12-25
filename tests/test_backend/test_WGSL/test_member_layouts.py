"""WGSL structures keep the byte offsets of ``@align``, ``@size`` and the uniform address space (section 14.4)."""

import re

import pytest

import crosstl

STRUCTURES = """
struct Inner { @size(16) a: f32, b: vec2<f32>, }
struct Light { @align(16) pos: vec2<f32>, power: f32, @align(16) ids: u32, @size(32) k: f32, z: f32, }
"""

# The offsets of the members and the size, by the rules of WGSL section 14.4.1.
LIGHT_OFFSETS = {"pos": 0, "power": 8, "ids": 16, "k": 20, "z": 52}
LIGHT_SIZE = 64


def _module(declarations, body):
    return f"""{STRUCTURES}{declarations}
@group(0) @binding(9) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
{body}
}}
"""


def _translate(source, backend, tmp_path):
    path = tmp_path / "module.wgsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _offsets(assembly, member):
    """The offsets of the laid out structure in SPIR-V that has ``member``, by member name."""
    for struct in re.findall(rf'OpMemberName (%\w+) \d+ "{member}"', assembly):
        names = dict(re.findall(rf'OpMemberName {struct} (\d+) "(\w+)"', assembly))
        places = dict(
            re.findall(rf"OpMemberDecorate {struct} (\d+) Offset (\d+)", assembly)
        )
        if places:
            return {
                name: int(places[index])
                for index, name in names.items()
                if not name.startswith("padding")
            }
    raise AssertionError(f"no laid out structure has a member {member}")


@pytest.mark.parametrize("space", ["storage, read_write", "storage", "uniform"])
def test_align_and_size_keep_their_offsets(space, tmp_path):
    source = _module(
        f"@group(0) @binding(0) var<{space}> lights: array<Light, 3>;",
        "  o[0] = lights[id.x].z;",
    )
    assembly = _translate(source, "vulkan", tmp_path)
    assert _offsets(assembly, "power") == LIGHT_OFFSETS
    assert f"ArrayStride {LIGHT_SIZE}" in assembly


def test_a_structure_that_holds_a_padded_one_is_placed_like_wgsl(tmp_path):
    source = _module(
        "struct U { t: f32, inner: Inner, s: f32, arr: array<Light, 2>, }\n"
        "@group(0) @binding(0) var<storage> u: U;",
        "  o[0] = u.arr[id.x].z + u.s + u.inner.b.x;",
    )
    assembly = _translate(source, "vulkan", tmp_path)
    assert _offsets(assembly, "inner") == {"t": 0, "inner": 8, "s": 32, "arr": 48}


def test_a_constructor_fills_the_padding(tmp_path):
    source = _module(
        "@group(0) @binding(0) var<storage, read_write> inner: array<Inner>;",
        "  inner[0] = Inner(2.0, vec2<f32>(3.0, 4.0));\n  inner[1] = Inner();",
    )
    crossgl = _translate(source, "cgl", tmp_path)
    assert "Inner(2.0, 0u, 0u, 0u, vec2(3.0, 4.0))" in crossgl
    assert "Inner(0.0, 0u, 0u, 0u, vec2(0.0))" in crossgl


def test_a_uniform_whose_layout_is_not_std140_names_the_one_it_has(tmp_path):
    source = _module(
        "struct P { m: mat2x2<f32>, s: f32, }\n"
        "@group(0) @binding(0) var<uniform> p: P;\n"
        "@group(0) @binding(1) var<uniform> m: mat4x4<f32>;",
        "  o[0] = p.m[1].y + p.s + m[1].x;",
    )
    crossgl = _translate(source, "cgl", tmp_path)
    assert "@binding(0) @buffer_layout(std430) { P p; }" in crossgl
    assert "uniform mat4 m @set(0) @binding(1);" in crossgl
    # The columns are 8 bytes apart, so the second one ends the first register.
    assembly = _translate(source, "vulkan", tmp_path)
    assert _offsets(assembly, "s") == {"m": 0, "s": 16}
    assert "MatrixStride 8" in assembly
    assert re.search(r"registers\[0\]\.zw", _translate(source, "directx", tmp_path))
