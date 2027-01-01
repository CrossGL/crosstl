"""``ConstantBuffer<T>`` holds its ``T`` under HLSL's packing rules, as a ``cbuffer`` does."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SCENE = (
    "struct Scene { float a; float3 b; float e[2]; float f; float2 g; float3 h; };\n"
)
OBJECT = "ConstantBuffer<Scene> scene : register(b0);\n"
BLOCK = "cbuffer scene_block : register(b0) { Scene scene; };\n"
KERNEL = """RWStructuredBuffer<float> o : register(u1);
%s
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    %s
}
"""
MEMBERS = """o[0] = scene.b.x;
    o[1] = scene.e[1];
    o[2] = scene.f;
    o[3] = scene.g.y;
    o[4] = scene.h.z;"""
# HLSL starts b at byte 4, e at 16 with 16 bytes between its elements, f at 36, g at 40 and h at 48.
HOST = "f", [float(value) for value in range(16)]
EXPECTED = [1.0, 8.0, 9.0, 11.0, 14.0]
# rust-gpu refuses the block, whose members no Rust structure places there.
TARGETS = [target for target in VALUE_TARGETS if target != "rust"]


def _translate(tmp_path, source, target):
    path = tmp_path / "scene.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("declaration", (OBJECT, BLOCK))
def test_the_members_are_at_the_bytes_of_hlsl(tmp_path, declaration, target):
    source = SCENE + declaration + KERNEL % ("", MEMBERS)
    _scene, written = kernel_values(
        tmp_path,
        source,
        target,
        [HOST, ("f", [0.0] * 5)],
        1,
        suffix=".hlsl",
        dx_layout=True,
    )
    assert written == EXPECTED


@pytest.mark.parametrize("target", TARGETS)
def test_functions_and_copies_read_the_same_bytes(tmp_path, target):
    helpers = (
        "float pick(Scene s, uint i) { return s.e[i] + s.f; }\n"
        "float direct(uint i) { return scene.e[i] + scene.h.x; }"
    )
    body = "Scene copy = scene; o[0] = pick(scene, id.x); o[1] = direct(1); o[2] = copy.g.x;"
    source = SCENE + OBJECT + KERNEL % (helpers, body)
    _scene, written = kernel_values(
        tmp_path,
        source,
        target,
        [HOST, ("f", [0.0] * 3)],
        1,
        suffix=".hlsl",
        dx_layout=True,
    )
    assert written == [4.0 + 9.0, 8.0 + 12.0, 10.0]


@pytest.mark.parametrize("target", ("metal", "opengl", "gles", "vulkan", "wgsl"))
def test_the_object_is_written_as_the_block_is(tmp_path, target):
    kernel = KERNEL % ("", MEMBERS)
    written = _translate(tmp_path, SCENE + OBJECT + kernel, target)
    assert written == _translate(tmp_path, SCENE + BLOCK + kernel, target)


def test_metal_packs_a_scalar_behind_three_components(tmp_path):
    source = (
        "struct Scene { float3 a; float b; };\n"
        + OBJECT
        + KERNEL % ("", "o[0] = scene.a.x + scene.b;")
    )
    code = _translate(tmp_path, source, "metal")
    # A float3 takes 16 bytes in Metal, and HLSL puts b at byte 12.
    assert "packed_float3 a;" in code


def test_hlsl_output_keeps_the_object(tmp_path):
    source = SCENE + OBJECT + KERNEL % ("", MEMBERS)
    code = _translate(tmp_path, source, "directx")
    assert "ConstantBuffer<Scene> scene : register(b0);" in code


def test_a_push_constant_keeps_its_own_layout(tmp_path):
    source = (
        "struct Scene { float a; float2 b; };\n"
        "[[vk::push_constant]] ConstantBuffer<Scene> scene;\n"
        + KERNEL % ("", "o[0] = scene.b.x;")
    )
    code = _translate(tmp_path, source, "cgl")
    assert "hlsl_cbuffer" not in code


CAMERA = (
    "struct Camera { float4x4 view; float4 eye; float near; float far; };\n"
    "ConstantBuffer<Camera> camera : register(b0);\n"
)


@pytest.mark.parametrize(
    "target, declaration",
    [
        ("metal", "constant Camera& camera [[buffer(0)]]"),
        ("opengl", "uniform Camera {"),
        ("slang", "ConstantBuffer<Camera> camera"),
        ("vulkan", '"camera"'),
    ],
)
def test_an_object_that_every_layout_places_alike_keeps_its_name(
    tmp_path, target, declaration
):
    code = _translate(tmp_path, CAMERA + KERNEL % ("", "o[0] = camera.far;"), target)
    assert declaration in code
    assert "camera_block" not in code


OFFSET = "struct Scene { float a; [[vk::offset(%d)]] float b; };\n" + OBJECT


@pytest.mark.parametrize("offset", (4, 8))
def test_metal_and_opencl_place_a_member_at_its_offset(tmp_path, offset):
    source = OFFSET % offset + KERNEL % ("", "o[0] = scene.b;")
    padding = {"metal": "_pad", "opencl": "cgl_pad"}
    for target, name in padding.items():
        assert (name in _translate(tmp_path, source, target)) == (offset != 4)


def test_opencl_refuses_offsets_that_hlsl_does_not_mix(tmp_path):
    source = (
        "cbuffer Block : register(b0) { [[vk::offset(16)]] float a; float b; };\n"
        + KERNEL % ("", "o[0] = a + b;")
    )
    with pytest.raises(Exception, match="mixes packoffset members"):
        _translate(tmp_path, source, "opencl")


def _shared_light(array):
    member, name = ("lights[2]", "lights[1]") if array else ("light", "light")
    return f"""
struct Light {{ float3 colour; float range; }};
cbuffer Scene : register(b0) {{ float4 prefix; Light {member}; }};
ConstantBuffer<Light> other : register(b1);
RWStructuredBuffer<float> dst : register(u2);
[numthreads(1, 1, 1)]
void CSMain() {{
    dst[0] = {name}.colour.y;
    dst[1] = {name}.range;
    dst[2] = other.colour.z;
    dst[3] = other.range;
}}
"""


@pytest.mark.parametrize("array", [False, True])
def test_a_structure_inside_a_cbuffer_is_not_itself_a_block(tmp_path, array):
    # The cbuffer member and ConstantBuffer both use std140, but only the
    # descriptor's own type may have the Block decoration.
    code = _translate(tmp_path, _shared_light(array), "vulkan")
    blocks = set(re.findall(r"OpDecorate (%\w+) Block\b", code))
    assert len(blocks) == 2
    for members in re.findall(r"OpType(?:Struct|Array) (.*)", code):
        assert blocks.isdisjoint(members.split())
    if validators.available("spirv"):
        verdict = validators.validate("spirv", code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("array", [False, True])
def test_nested_and_standalone_constant_buffers_read_their_own_bytes(tmp_path, array):
    prefix = [99.0, 98.0, 97.0, 96.0] * (2 if array else 1)
    _, _, written = kernel_values(
        tmp_path,
        _shared_light(array),
        "vulkan",
        [
            ("f", prefix + [1, 2, 3, 4]),
            ("f", [11, 12, 13, 14]),
            ("f", [-1] * 5),
        ],
        1,
        suffix=".hlsl",
    )
    assert written == [2, 4, 13, 14, -1]
