"""Metal ``[[patch]]`` vertex functions as GLSL and SPIR-V tessellation evaluation shaders.

The function takes its buffers, textures and samplers as parameters, and the render pipeline sets the spacing and
winding that GLSL declares in the shader. See :mod:`crosstl.backend.Metal.post_tessellation_import`.
"""

from __future__ import annotations

import shutil
import struct
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import MetalSourceRefusal
from crosstl.translator.semantics.tessellation_patches import (
    TessellationPatchUnsupportedError,
)

SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct ControlPoint { float4 position [[attribute(0)]]; float2 uv [[attribute(1)]]; };
struct Patch { patch_control_point<ControlPoint> points; };
struct Frame { float4x4 transform; float3 offset; float scale; };
struct Varyings { float4 position [[position]]; float4 color; float height; };

static float heightAt(texture2d<float> map, sampler s, float2 uv) { return map.sample(s, uv, level(0)).x; }

[[patch(triangle, 3)]]
vertex Varyings patchVertex(Patch in [[stage_in]], float3 where [[position_in_patch]], uint id [[patch_id]],
                            constant Frame& frame [[buffer(1)]], const device float* extra [[buffer(2)]],
                            constant float& bias [[buffer(3)]],
                            texture2d<float> map [[texture(0)]], sampler s [[sampler(0)]]) {
    Varyings out;
    float4 p = 0;
    float2 uv = 0;
    for (int i = 0; i < 3; i++) {
        p += in.points[i].position * where[i];
        uv += in.points[i].uv * where[i];
    }
    out.height = heightAt(map, s, uv) * frame.scale + extra[id + 1] + bias;
    out.position = frame.transform * p;
    out.color = float4(frame.offset, uv.x);
    return out;
}

fragment float4 patchFragment(Varyings in [[stage_in]]) { return float4(in.color.xyw, in.height); }
"""

VERTEX = """#version 430 core
layout(location = 0) out vec4 position;
layout(location = 1) out vec2 uv;
void main() {
  position = vec4(gl_VertexID == 1 ? 3.0 : -1.0, gl_VertexID == 2 ? 3.0 : -1.0, 0.0, 1.0);
  uv = vec2(0.375);
}
"""

MODES = {
    "domain_partitioning": "fractional_even",
    "domain_output_topology": "triangle_cw",
}


def _translate(tmp_path, entry="patchVertex", backend="opengl", **options):
    path = tmp_path / "patch.metal"
    path.write_text(SOURCE, encoding="utf-8")
    return crosstl.translate(
        str(path),
        backend=backend,
        entry_point=entry,
        format_output=False,
        source_options=options,
    )


def test_the_options_become_the_layout_of_the_evaluation_shader(tmp_path):
    code = _translate(tmp_path, **MODES)
    assert "layout(triangles, fractional_even_spacing, cw) in;" in code
    if shutil.which("glslangValidator") is None:
        return
    shader = tmp_path / "patch.tese"
    shader.write_text(code, encoding="utf-8")
    for arguments in ([], ["-G", "-o", str(tmp_path / "patch.spv")]):
        result = subprocess.run(
            ["glslangValidator", *arguments, str(shader)],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("option", sorted(MODES))
def test_opengl_output_needs_both_options(tmp_path, option):
    others = {name: value for name, value in MODES.items() if name != option}
    with pytest.raises(TessellationPatchUnsupportedError, match=option) as error:
        _translate(tmp_path, **others)
    assert error.value.reason_code == "domain-without-hull"


@pytest.mark.parametrize("option", sorted(MODES))
def test_an_unknown_mode_is_refused(tmp_path, option):
    with pytest.raises(MetalSourceRefusal, match=option):
        _translate(tmp_path, **{option: "triangles"})


def test_metal_output_leaves_the_modes_to_the_pipeline(tmp_path):
    code = _translate(tmp_path, None, "metal", **MODES)
    assert code == _translate(tmp_path, None, "metal")
    assert "[[patch(triangle, 3)]]" in code


def test_the_vulkan_module_declares_the_modes_and_is_valid(tmp_path):
    code = _translate(tmp_path, backend="vulkan", **MODES)
    for mode in ("Triangles", "SpacingFractionalEven", "VertexOrderCw"):
        assert mode in code
    if shutil.which("spirv-as") is None or shutil.which("spirv-val") is None:
        return
    text, module = tmp_path / "patch.spvasm", tmp_path / "patch.spv"
    text.write_text(code, encoding="utf-8")
    for command in (
        ["spirv-as", "--target-env", "vulkan1.1", str(text), "-o", str(module)],
        ["spirv-val", "--target-env", "vulkan1.1", str(module)],
    ):
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr


def test_a_patch_is_drawn_with_the_values_of_its_resources(tmp_path):
    moderngl = pytest.importorskip("moderngl")
    evaluation = _translate(tmp_path, **MODES)
    fragment = _translate(tmp_path, "patchFragment", **MODES)
    try:
        context = moderngl.create_standalone_context(backend="egl")
    except Exception as error:  # noqa: BLE001
        pytest.skip(f"no OpenGL context: {error}")
    try:
        if context.version_code < 440:
            pytest.skip("the driver's OpenGL is older than the output's")
        program = context.program(
            vertex_shader=VERTEX,
            tess_evaluation_shader=evaluation,
            fragment_shader=fragment,
        )
        identity = [float(row == column) for row in range(4) for column in range(4)]
        # float4x4, float3 (16 bytes) and float.
        frame = struct.pack("<24f", *identity, 0.25, 0.5, 0.75, 0, 2.0, 0, 0, 0)
        context.buffer(frame).bind_to_uniform_block(1)
        context.buffer(struct.pack("<2f", 100.0, 0.5)).bind_to_storage_buffer(2)
        context.buffer(struct.pack("<4f", 8.0, 0, 0, 0)).bind_to_uniform_block(3)
        texture = context.texture((1, 1), 1, struct.pack("<f", 0.75), dtype="f4")
        texture.use(0)
        target = context.framebuffer([context.texture((8, 8), 4, dtype="f4")])
        target.use()
        context.patch_vertices = 3
        context.vertex_array(program, []).render(moderngl.PATCHES, vertices=3)
        pixel = struct.unpack_from(
            "<4f", target.read(components=4, dtype="f4"), 16 * (8 * 4 + 4)
        )
    finally:
        context.release()
    assert pixel == pytest.approx((0.25, 0.5, 0.375, 0.75 * 2.0 + 0.5 + 8.0))


def test_split_patch_vertex_artifact_uses_the_evaluation_stage(tmp_path):
    path = tmp_path / "terrain.metal"
    path.write_text(SOURCE + "\nkernel void fill() {}\nkernel void update() {}\n")
    files = crosstl.translate_artifacts(
        str(path), backend="opengl", source_options=MODES
    )
    by_name = {a.entry_point: a for a in files}
    assert {name: a.stage for name, a in by_name.items()} == {
        "patchVertex": "tessellation_evaluation",
        "patchFragment": "fragment",
        "fill": "compute",
        "update": "compute",
    }
    text = by_name["patchVertex"].code
    assert "layout(triangles, fractional_even_spacing, cw) in;" in text
    assert "gl_TessCoord" in text
