"""Vertex and fragment entry points with ``out`` parameters in Rust output, and rust-gpu ones as Rust input.

rust-gpu declares every output of a stage as a ``&mut`` parameter, as GLSL-style CrossGL declares it ``out``. The body
writes a local of the parameter's name, which is copied to the output wherever the entry point returns.
"""

from __future__ import annotations

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)
from tests.test_translator.test_codegen.test_rust_codegen import (
    assert_generated_rust_smoke_compiles,
)

VERTEX = """
struct Varyings { vec2 uv @ TEXCOORD0; float fog @ TEXCOORD1; };
shader Outputs {
    vertex {
        void main(vec4 position @ location(0), uint id @ gl_InstanceIndex, out vec4 at @ gl_Position,
                  out Varyings rest, out float clip[2] @ gl_ClipDistance) {
            at = position;
            rest.uv = position.xy;
            rest.fog = 1.0;
            clip[0] = position.x;
            clip[1] = float(id);
            if (id > 3u) { return; }
            at.x += 1.0;
        }
    }
}
"""


def _rust(source, tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    try:
        assert_generated_rust_smoke_compiles(code, tmp_path)
    except pytest.skip.Exception:
        pass
    return code


def test_each_output_is_written_wherever_the_entry_returns(tmp_path):
    code = _rust(VERTEX, tmp_path)
    assert "#[spirv(position)] at_out: &mut Vec4" in code
    assert "#[spirv(location = 5)] rest_uv: &mut Vec2" in code
    assert "#[spirv(location = 6)] rest_fog: &mut f32" in code
    assert "#[spirv(clip_distance)] clip_out: &mut [f32; 2]" in code
    assert "let mut at: Vec4 = " in code
    for write in ("*at_out = at;", "*rest_uv = rest.uv;", "*clip_out = clip;"):
        assert code.count(write) == 2


def test_an_inout_parameter_of_an_entry_point_is_refused(tmp_path):
    with pytest.raises(RustLoweringRefused, match="'rest' is an inout parameter"):
        _rust(VERTEX.replace("out Varyings rest", "inout Varyings rest"), tmp_path)


def _fragment(modes, parameters, body):
    return f"""#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(fragment{modes})]
pub fn main(uv: Vec2, {parameters}) {{ {body} }}
"""


def test_several_colours_and_the_depth_keep_their_attachments(tmp_path):
    crossgl, rust = round_trip(
        _fragment(
            "(depth_replacing, depth_greater)",
            "#[spirv(location = 0)] a: &mut Vec4, #[spirv(location = 1)] b: &mut Vec4, "
            "#[spirv(frag_depth)] depth: &mut f32",
            "*a = uv.xyxy(); *b = Vec4::ONE; *depth = uv.x;",
        ),
        tmp_path,
    )
    assert "out float depth @ gl_FragDepth @ depth_greater" in crossgl
    assert "#[spirv(fragment(depth_replacing, depth_greater))]" in rust
    assert "#[spirv(location = 1)] b_out: &mut Vec4" in rust
    assert "*depth_out = depth;" in rust


def test_the_sample_mask_is_an_input_or_an_output(tmp_path):
    crossgl, rust = round_trip(
        _fragment(
            "",
            "#[spirv(sample_mask, flat)] covered: [u32; 1], color: &mut Vec4, #[spirv(sample_mask)] mask: &mut [u32; 1]",
            "*color = Vec4::ONE; mask[0] = covered[0] & 5;",
        ),
        tmp_path,
    )
    assert "uint covered[1] @ gl_SampleMaskIn" in crossgl
    assert "out uint mask[1] @ gl_SampleMask" in crossgl
    assert rust.count("spirv(sample_mask") == 2


def test_the_instance_index_counts_from_the_base_instance():
    source = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(vertex)]
pub fn main(#[spirv(instance_index)] id: u32, #[spirv(position)] at: &mut Vec4) { *at = Vec4::splat(id as f32); }
"""
    assert "uint id @ gl_InstanceIndex" in translate(source, "cgl")
    glsl = translate(source, "opengl")
    assert "gl_BaseInstance" in glsl


@pytest.mark.parametrize(
    "declarations, reason",
    [
        (
            "layout(location = 0, index = 0) out vec4 a;\nlayout(location = 0, index = 1) out vec4 b;\n"
            "void main() { a = vec4(1.0); b = vec4(0.5); }",
            "dual-source blending",
        ),
        (
            "layout(location = 0) in vec2 a;\nlayout(location = 0, component = 2) flat in int b;\n"
            "layout(location = 0) out vec4 c;\nvoid main() { c = vec4(a, float(b), 1.0); }",
            "by component",
        ),
    ],
)
def test_two_variables_at_one_location_are_refused(tmp_path, declarations, reason):
    path = tmp_path / "shared.frag"
    path.write_text(f"#version 450\n{declarations}\n")
    with pytest.raises(RustLoweringRefused, match=reason):
        crosstl.translate(str(path), backend="rust", format_output=False)
