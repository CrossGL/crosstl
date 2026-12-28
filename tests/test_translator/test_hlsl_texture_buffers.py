"""HLSL's ``TextureBuffer<T>``, and buffers of one structure that a function takes as parameters."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SCENE = (
    "struct Scene { float a; float3 b; float e[2]; float f; float2 g; float3 h; };\n"
)
TEXTURE_BUFFER = "TextureBuffer<Scene> scene : register(t0);\n"
CONSTANT_BUFFER = "ConstantBuffer<Scene> scene : register(b0);\n"
KERNEL = """RWStructuredBuffer<float> o : register(u1);
%s
[numthreads(1, 1, 1)]
void CSMain(uint3 id : SV_DispatchThreadID) {
    %s
}
"""
MEMBERS = KERNEL % (
    "",
    "o[0] = scene.b.x; o[1] = scene.e[1]; o[2] = scene.f; o[3] = scene.h.z;",
)
# HLSL starts b at byte 4, e at 16 with 16 bytes between its elements, f at 36, g at 40 and h at 48.
HOST = "f", [float(value) for value in range(16)]
# rust-gpu refuses the block, whose members no Rust structure places there.
TARGETS = [target for target in VALUE_TARGETS if target != "rust"]


def _translate(tmp_path, source, target):
    path = tmp_path / "scene.hlsl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _values(tmp_path, source, target, count):
    buffers = [HOST, ("f", [0.0] * count)]
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix=".hlsl", dx_layout=True
    )[1]


@pytest.mark.parametrize("target", TARGETS)
def test_the_members_are_at_the_bytes_of_hlsl(tmp_path, target):
    written = _values(tmp_path, SCENE + TEXTURE_BUFFER + MEMBERS, target, 4)
    assert written == [1.0, 8.0, 9.0, 14.0]


@pytest.mark.parametrize("buffer", ("TextureBuffer", "ConstantBuffer"))
@pytest.mark.parametrize("target", TARGETS)
def test_a_function_reads_the_buffer_it_is_given(tmp_path, target, buffer):
    declaration = TEXTURE_BUFFER if buffer == "TextureBuffer" else CONSTANT_BUFFER
    helper = f"float pick({buffer}<Scene> s, uint i) {{ return s.e[i] + s.g.y; }}"
    source = (
        SCENE
        + declaration
        + KERNEL % (helper, "o[0] = pick(scene, id.x); o[1] = pick(scene, 1);")
    )
    assert _values(tmp_path, source, target, 2) == [4.0 + 11.0, 8.0 + 11.0]


def test_hlsl_output_keeps_the_texture_buffer(tmp_path):
    code = _translate(tmp_path, SCENE + TEXTURE_BUFFER + MEMBERS, "directx")
    assert "TextureBuffer<Scene> scene : register(t0);" in code


@pytest.mark.parametrize("target", ("metal", "opengl", "vulkan", "wgsl", "slang"))
def test_other_output_binds_a_constant_buffer(tmp_path, target):
    code = _translate(tmp_path, SCENE + TEXTURE_BUFFER + MEMBERS, target)
    assert "TextureBuffer" not in code


BUFFERS = """struct Light { float4 at; float power; };
TextureBuffer<Light> light : register(t0);
ConstantBuffer<Light> other : register(b0);
tbuffer Table : register(t1) { float4 first; };
cbuffer Params : register(b1) { float4 second; };
"""


def test_texture_and_constant_registers_do_not_share_a_binding(tmp_path):
    source = BUFFERS + KERNEL % (
        "",
        "o[0] = light.power + other.power + first.x + second.y;",
    )
    code = _translate(tmp_path, source, "opengl")
    bindings = [
        re.search(r"(\d+)\)+ uniform", line)[1]
        for line in code.splitlines()
        if line.startswith("layout(std140")
    ]
    assert sorted(bindings) == ["0", "1", "2", "3"]


@pytest.mark.parametrize("target", ("directx", "opengl", "slang", "vulkan", "wgsl"))
def test_every_kind_of_constant_block_is_accepted_together(tmp_path, target):
    from tools.coverage import validators

    source = BUFFERS + KERNEL % (
        "",
        "o[0] = light.power + other.power + first.x + second.y;",
    )
    code = _translate(tmp_path, source, target)
    backend = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if not validators.available(backend):
        pytest.skip(f"no compiler for {target}")
    verdict = validators.validate(backend, code, "compute")
    assert verdict.accepted, verdict.log
