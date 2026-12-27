"""rust-gpu shaders whose vertex and fragment stages share push constants and helper functions."""

import pytest

import crosstl

PUSHED = """
use spirv_std::spirv;
use spirv_std::glam::{Mat4, Vec3, Vec4};
#[repr(C)] #[derive(Copy, Clone)] pub struct Push { pub model: Mat4, pub material: u32 }
#[spirv(vertex)]
pub fn vs(p: Vec3, #[spirv(push_constant)] pc: &Push, #[spirv(position)] o: &mut Vec4) {
    *o = pc.model * p.extend(1.0);
}
#[spirv(fragment)]
pub fn fs(#[spirv(push_constant)] pc: &Push, out: &mut Vec4) { *out = Vec4::splat(pc.material as f32); }
"""
SLOPE = """
use spirv_std::{spirv, arch::{ddx, ddy}};
use spirv_std::glam::{Vec2, Vec3, Vec4};
fn scaled(p: Vec3) -> Vec3 { p * 2.0 }
fn slope(p: Vec3, uv: Vec2) -> Vec3 {
    let (dp, du) = (ddx(p), ddy(uv));
    (dp * du.y).normalize()
}
#[spirv(vertex)]
pub fn vs(p: Vec3, #[spirv(position)] o: &mut Vec4, w: &mut Vec3, uv: &mut Vec2) {
    *o = scaled(p).extend(1.0); *w = p; *uv = Vec2::ZERO;
}
#[spirv(fragment)]
pub fn fs(w: Vec3, uv: Vec2, out: &mut Vec4) { *out = slope(scaled(w), uv).extend(1.0); }
"""


def _translated(tmp_path, source, target):
    path = tmp_path / "s.rs"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_hlsl_declares_shared_push_constants_once(tmp_path):
    code = _translated(tmp_path, PUSHED, "directx")
    assert code.count("[[vk::push_constant]]") == 1
    assert code.count("cbuffer pc_block") == 1


@pytest.mark.parametrize("target", ("metal", "opengl", "vulkan", "wgsl", "rust"))
def test_shared_push_constants_reach_the_other_targets(tmp_path, target):
    assert _translated(tmp_path, PUSHED, target)


def test_rust_takes_derivatives_in_a_function_of_the_fragment_stage(tmp_path):
    code = _translated(tmp_path, SLOPE, "rust")
    assert "Derivative::dfdx" in code and "Derivative::dfdy" in code


def test_rust_refuses_derivatives_that_the_vertex_stage_reaches(tmp_path):
    source = SLOPE.replace("*w = p;", "*w = slope(p, Vec2::ZERO);")
    with pytest.raises(Exception, match="dFdx"):
        _translated(tmp_path, source, "rust")
