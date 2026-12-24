"""A ``&mut T`` parameter of a Rust vertex or fragment entry point is a stage output, whatever its attribute (#3586).

rust-gpu makes it an ``Output`` variable. The importer once wrote ``out`` only for a color without an attribute and
for ``position``. Every other output became an input: targets refused a built-in one such as ``frag_depth``, and wrote
a color at ``location = 1`` or a vertex varying as an input of the stage.
"""

import re
import shutil
import subprocess

import pytest

import crosstl

HEADER = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

"""


def fragment(parameter, body):
    return (
        f"{HEADER}#[spirv(fragment)]\npub fn main(uv: Vec2, color: &mut Vec4, {parameter}) {{\n"
        f"    *color = Vec4::new(uv.x, uv.y, 0.0, 1.0);\n    {body}\n}}\n"
    )


def vertex(parameter, body):
    return (
        f"{HEADER}#[spirv(vertex)]\npub fn main(p: Vec4, #[spirv(position)] pos: &mut Vec4, {parameter}) {{\n"
        f"    *pos = p;\n    {body}\n}}\n"
    )


OUTPUTS = {
    "depth": (
        fragment("#[spirv(frag_depth)] depth: &mut f32", "*depth = uv.x * 0.5;"),
        "out float depth @ gl_FragDepth",
    ),
    "stencil": (
        fragment("#[spirv(frag_stencil_ref_ext)] stencil: &mut i32", "*stencil = 3;"),
        "out int stencil @ gl_FragStencilRefEXT",
    ),
    "second-color": (
        fragment("#[spirv(location = 1)] glow: &mut Vec4", "*glow = *color;"),
        "out vec4 glow @ location(1)",
    ),
    "varying": (
        vertex("tint: &mut Vec4", "*tint = p;"),
        "out vec4 tint @ location(0)",
    ),
    "flat-varying": (
        vertex("#[spirv(flat)] id: &mut u32", "*id = 1;"),
        "out uint id @ flat @ location(0)",
    ),
    "point-size": (
        vertex("#[spirv(point_size)] size: &mut f32", "*size = 4.0;"),
        "out float size @ gl_PointSize",
    ),
    "layer": (
        vertex("#[spirv(layer)] slice: &mut i32", "*slice = 1;"),
        "out int slice @ gl_Layer",
    ),
}


def translate(tmp_path, source, backend):
    path = tmp_path / "probe.rs"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("name", OUTPUTS)
def test_imports_as_an_output(tmp_path, name):
    source, declaration = OUTPUTS[name]
    parameters = re.search(
        r"void main\((.*)\) \{", translate(tmp_path, source, "cgl")
    ).group(1)
    assert parameters.split(", ")[-1] == declaration


@pytest.mark.parametrize(
    "name, declaration",
    [
        ("depth", "gl_FragDepth = (uv.x * 0.5);"),
        ("second-color", "layout(location = 1) out vec4 glow;"),
        ("varying", "out vec4 tint;"),
        ("point-size", "gl_PointSize = 4.0;"),
    ],
)
def test_glsl_writes_the_output(tmp_path, name, declaration):
    assert declaration in translate(tmp_path, OUTPUTS[name][0], "opengl")


@pytest.mark.parametrize("name", OUTPUTS)
def test_spirv_is_valid(tmp_path, name):
    if not (shutil.which("spirv-as") and shutil.which("spirv-val")):
        pytest.skip("spirv-as and spirv-val are not installed")
    (tmp_path / "out.spvasm").write_text(
        translate(tmp_path, OUTPUTS[name][0], "vulkan")
    )
    for command in (
        ["spirv-as", "--target-env", "vulkan1.2", "out.spvasm", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.2", "out.spv"],
    ):
        checked = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert checked.returncode == 0, checked.stdout + checked.stderr


@pytest.mark.parametrize(
    "parameter, declaration",
    [
        (
            "#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &mut [f32]",
            "RWStructuredBuffer<float> data @ set(0) @ binding(0)",
        ),
        ("#[spirv(sample_id, flat)] sample: u32", "uint sample @ gl_SampleID @ flat"),
        ("tint: Vec4", "vec4 tint @ location(1)"),
    ],
    ids=["storage-buffer", "built-in input", "varying input"],
)
def test_resources_and_inputs_stay_as_they_were(tmp_path, parameter, declaration):
    output = translate(tmp_path, fragment(parameter, ""), "cgl")
    assert f", {declaration})" in output
    assert f"out {declaration}" not in output
