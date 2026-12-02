"""The ``vec4`` result of a vertex or tessellation-evaluation entry that carries no semantic is the position.

GLSL, HLSL, Metal and Slang output write such a vertex result as ``gl_Position``, ``SV_POSITION`` or a Metal
``float4`` vertex result, which Metal defines as the position, so the Metal importer writes no semantic for it.
SPIR-V output used to store it to a user output at location 0, which leaves the position undefined, and WGSL output
wrote ``-> vec4<f32>`` without a binding, which naga rejects ("Entry point arguments and return values must all
have bindings"). Slang output of a Metal post-tessellation vertex function (a domain shader) wrote no
``SV_Position`` either.
"""

import os
import re
import shutil
import subprocess

import pytest

import crosstl

CROSSGL_VERTEX = """shader S {
    vertex {
        vec4 main(vec3 p @ POSITION) {
            return vec4(p, 1.0);
        }
    }
    fragment {
        vec4 main() @ gl_FragColor { return vec4(1.0); }
    }
}
"""

CROSSGL_VEC3_VERTEX = """shader S {
    vertex {
        vec3 main(vec3 p @ POSITION) {
            return p;
        }
    }
}
"""

METAL_VERTEX = """#include <metal_stdlib>
using namespace metal;
vertex float4 probe(uint vid [[vertex_id]]) {
    return float4(float(vid), 0.0, 0.0, 1.0);
}
"""

METAL_POST_TESSELLATION_VERTEX = """#include <metal_stdlib>
using namespace metal;

struct ControlPoint {
    float4 position [[attribute(0)]];
};

struct Patch {
    patch_control_point<ControlPoint> points;
    float4 extra [[attribute(1)]];
};

[[patch(triangle, 3)]]
vertex float4 probe(Patch patch [[stage_in]], float3 coord [[position_in_patch]]) {
    return patch.points[0].position * coord.x + patch.extra * coord.y;
}
"""


def translate(tmp_path, source, suffix, backend):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def is_decorated(assembly, name, decoration):
    """Whether the variable named ``name`` has ``decoration``, with or without spirv-dis's friendly ids."""
    ids = re.findall(rf'OpName (%\S+) "{re.escape(name)}"', assembly)
    return any(f"OpDecorate {ident} {decoration}" in assembly for ident in ids)


def run(command, cwd, env=None):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True, env=env)
    assert result.returncode == 0, result.stdout + result.stderr


def check_spirv(tmp_path, assembly):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        return
    (tmp_path / "out.spvasm").write_text(assembly)
    run(
        ["spirv-as", "--target-env", "vulkan1.2", "out.spvasm", "-o", "out.spv"],
        tmp_path,
    )
    run(["spirv-val", "--target-env", "vulkan1.2", "out.spv"], tmp_path)


def check_wgsl(tmp_path, code):
    if shutil.which("naga") is None:
        return
    (tmp_path / "out.wgsl").write_text(code)
    run(["naga", "out.wgsl"], tmp_path)


@pytest.mark.parametrize(
    ("source", "suffix"),
    [(CROSSGL_VERTEX, ".cgl"), (METAL_VERTEX, ".metal")],
    ids=["crossgl", "metal"],
)
def test_spirv_writes_an_unsemantic_vertex_vec4_result_to_the_position(
    tmp_path, source, suffix
):
    assembly = translate(tmp_path, source, suffix, "vulkan")
    assert is_decorated(assembly, "gl_Position", "BuiltIn Position")
    assert "CrossGL_vertex_output_" not in assembly
    check_spirv(tmp_path, assembly)


def test_spirv_writes_a_tessellated_vertex_vec4_result_to_the_position(tmp_path):
    assembly = translate(tmp_path, METAL_POST_TESSELLATION_VERTEX, ".metal", "vulkan")
    assert "OpEntryPoint TessellationEvaluation" in assembly
    assert is_decorated(assembly, "gl_Position", "BuiltIn Position")
    assert "CrossGL_tessellationevaluation_output_" not in assembly
    check_spirv(tmp_path, assembly)


def test_spirv_keeps_a_vec3_vertex_result_a_user_output(tmp_path):
    assembly = translate(tmp_path, CROSSGL_VEC3_VERTEX, ".cgl", "vulkan")
    assert "BuiltIn Position" not in assembly
    assert is_decorated(assembly, "CrossGL_vertex_output_main", "Location 0")


@pytest.mark.parametrize(
    ("source", "suffix", "signature"),
    [
        (
            CROSSGL_VERTEX,
            ".cgl",
            "fn vertex_main(@location(0) p: vec3<f32>) -> @builtin(position) vec4<f32>",
        ),
        (
            METAL_VERTEX,
            ".metal",
            "fn vertex_main(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32>",
        ),
    ],
    ids=["crossgl", "metal"],
)
def test_wgsl_binds_an_unsemantic_vertex_vec4_result_to_the_position(
    tmp_path, source, suffix, signature
):
    code = translate(tmp_path, source, suffix, "wgsl")
    assert signature in code
    assert "fn fragment_main() -> @location(0) vec4<f32>" in code or suffix == ".metal"
    check_wgsl(tmp_path, code)


def test_slang_gives_a_tessellated_vertex_vec4_result_sv_position(tmp_path):
    code = translate(tmp_path, METAL_POST_TESSELLATION_VERTEX, ".metal", "slang")
    assert ": SV_Position" in code
    slangc = shutil.which("slangc")
    if slangc is None:
        return
    (tmp_path / "out.slang").write_text(code)
    run(
        [slangc, "out.slang", "-target", "spirv", "-entry", "probe", "-stage", "domain"]
        + ["-o", "out.spv"],
        tmp_path,
        env={**os.environ, "SLANG_RUN_SPIRV_VALIDATION": "1"},
    )
