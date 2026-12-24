"""Inputs and outputs of rust-gpu vertex and fragment entries: their directions and locations.

An output with a location, a built-in output other than the position and a vertex output became inputs, a second
colour output became the first one's attachment, and HLSL output wrote an input without a semantic (#5484).
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused

VERTEX = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(vertex)]
pub fn main_vs(
    model: Mat4,
    uv: Vec2,
    #[spirv(vertex_index)] vid: u32,
    #[spirv(position)] clip: &mut Vec4,
    out_uv: &mut Vec2,
    #[spirv(flat)] kind: &mut u32,
) {
    *clip = model * Vec4::new(uv.x, uv.y, 0.0, 1.0);
    *out_uv = uv;
    *kind = vid;
}
"""

FRAGMENT = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(fragment)]
pub fn main_fs(
    #[spirv(frag_coord)] coord: Vec4,
    uv: Vec2,
    #[spirv(flat)] kind: u32,
    #[spirv(frag_depth)] depth: &mut f32,
    color: &mut Vec4,
    extra: &mut Vec4,
) {
    *depth = coord.z * 0.5;
    *color = Vec4::new(uv.x, uv.y, kind as f32, 1.0);
    *extra = *color;
}
"""


def translate(tmp_path, source, backend="cgl"):
    path = tmp_path / "shader.rs"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend=backend, source_backend="rust", format_output=False
    )


def entry_parameters(crossgl):
    return re.search(r"void main\((.*)\) \{", crossgl)[1]


def fragment_parameters(tmp_path, parameters):
    source = (
        "use spirv_std::glam::*;\nuse spirv_std::spirv;\n"
        f"#[spirv(fragment)]\npub fn main({parameters}) {{}}\n"
    )
    return entry_parameters(translate(tmp_path, source))


def test_vertex_inputs_and_outputs_count_locations_apart(tmp_path):
    # A matrix takes a location per column, so uv follows it at 4.
    assert entry_parameters(translate(tmp_path, VERTEX)) == (
        "mat4 model @ location(0), vec2 uv @ location(4), uint vid @ gl_VertexID, out vec4 clip @ gl_Position, "
        "out vec2 out_uv @ location(0), out uint kind @ flat @ location(1)"
    )


def test_fragment_outputs_are_attachments_in_order(tmp_path):
    assert entry_parameters(translate(tmp_path, FRAGMENT)) == (
        "vec4 coord @ gl_FragCoord, vec2 uv @ location(0), uint kind @ flat @ location(1), "
        "out float depth @ gl_FragDepth, out vec4 color @ location(0), out vec4 extra @ location(1)"
    )


@pytest.mark.parametrize(
    "parameters, expected",
    [
        ("color: &mut Vec4", "out vec4 color @ gl_FragColor"),
        (
            "#[spirv(location = 2)] color: &mut Vec4",
            "out vec4 color @ location(2)",
        ),
        # The location after an explicit one follows it.
        (
            "a: Vec2, #[spirv(location = 3)] b: Vec4, c: f32",
            "vec2 a @ location(0), vec4 b @ location(3), float c @ location(4)",
        ),
        (
            "rows: [Vec4; 3], after: Vec2",
            "vec4 rows[3] @ location(0), vec2 after @ location(3)",
        ),
    ],
)
def test_locations_follow_rust_gpu(tmp_path, parameters, expected):
    assert fragment_parameters(tmp_path, parameters) == expected


def test_location_after_an_array_of_unknown_size_is_refused(tmp_path):
    with pytest.raises(
        RustImportRefused, match="'after' takes the location after an array"
    ):
        fragment_parameters(tmp_path, "rows: [Vec4; N], after: Vec2")
    located = "rows: [Vec4; N], #[spirv(location = 5)] after: Vec2"
    assert fragment_parameters(tmp_path, located).endswith("vec2 after @ location(5)")


def test_resources_and_structures_take_no_location(tmp_path):
    source = """
struct VertexInput { #[location(0)] position: Vec3<f32>, }
#[vertex_shader]
pub fn vertex_main(input: VertexInput) -> Vec4<f32> { Vec4::new(input.position.x, 0.0, 0.0, 1.0) }
"""
    assert "vec4 main(VertexInput input)" in translate(tmp_path, source)
    parameters = fragment_parameters(
        tmp_path,
        "#[spirv(uniform, descriptor_set = 0, binding = 0)] scale: &Vec4, uv: Vec2",
    )
    assert parameters.endswith("vec2 uv @ location(0)")


@pytest.mark.parametrize(
    "source, stage",
    [(VERTEX, "vertex"), (FRAGMENT, "fragment")],
    ids=["vertex", "fragment"],
)
def test_translation_compiles(tmp_path, source, stage):
    hlsl = translate(tmp_path, source, "directx")
    if stage == "fragment":
        assert "SV_Target0" in hlsl and "SV_Target1" in hlsl
        assert re.search(r"float2 uv\s*: TEXCOORD0", hlsl), hlsl
    commands = {
        "directx": ("a.hlsl", ["dxc", "-T", f"{stage[0].replace('f', 'p')}s_6_0"]),
        "opengl": ("a.glsl", ["glslangValidator", "-S", stage[:4]]),
        "wgsl": ("a.wgsl", ["naga"]),
    }
    source = source.replace("model: Mat4", "model: Vec4")  # WGSL has no matrix input
    for backend, (name, command) in commands.items():
        code = translate(tmp_path, source, backend)
        if shutil.which(command[0]) is None:
            continue
        if backend == "directx":
            command += ["-E", "VSMain" if stage == "vertex" else "PSMain"]
        (tmp_path / name).write_text(code)
        result = subprocess.run(
            [*command, name], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr + code
