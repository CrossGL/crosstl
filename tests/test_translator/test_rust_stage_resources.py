"""Uniforms and combined images that the stages of a Rust program use."""

import pytest

import crosstl

SHARED_UNIFORM = """
#[derive(Copy, Clone)]
#[repr(C)]
pub struct L {
    pub p: Vec4,
    pub c: Vec4,
}
#[derive(Copy, Clone)]
#[repr(C)]
pub struct Scene {
    pub view: Mat4,
    pub count: u32,
    pub pad: [u32; 3],
    pub l: [L; 4],
}
#[spirv(vertex)]
pub fn main_vs(
    pos: Vec3,
    #[spirv(uniform, descriptor_set = 0, binding = 0)] scene: &Scene,
    #[spirv(position)] clip: &mut Vec4,
) {
    *clip = scene.view * pos.extend(1.0);
}
#[spirv(fragment)]
pub fn main_fs(#[spirv(uniform, descriptor_set = 0, binding = 0)] scene: &Scene, out: &mut Vec4) {
    *out = scene.l[1].c;
}
"""
COMBINED_IMAGE = """
use spirv_std::{Image2d, image::SampledImage};
#[spirv(fragment)]
pub fn main_fs(
    uv: Vec2,
    #[spirv(descriptor_set = 1, binding = 2)] orm: &SampledImage<Image2d>,
    out: &mut Vec4,
) {
    let mr = orm.sample(uv);
    let q = mr.y.max(0.05);
    *out = mr * q;
}
"""


def _translate(tmp_path, source, target, suffix=".rs"):
    path = tmp_path / f"stages{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_a_uniform_of_two_stages_is_one_resource(tmp_path):
    # The array of ``uint`` has another layout in a uniform than in Rust.
    source = """shader shared {
        struct Scene { mat4 view; uint pad[3]; }
        vertex {
            uniform Scene scene @ set(0) @ binding(0);
            void main(vec3 p @ location(0), out vec4 clip @ gl_Position) { clip = scene.view * vec4(p, 1.0); }
        }
        fragment {
            uniform Scene scene @ set(0) @ binding(0);
            void main(out vec4 color @ gl_FragColor) { color = scene.view[3]; }
        }
    }"""
    written = _translate(tmp_path, source, "rust", ".cgl")
    bound = (
        "#[spirv(uniform, descriptor_set = 0, binding = 0)] scene_block: &SceneBlock"
    )
    assert written.count(bound) == 2
    assert written.count("pub struct SceneBlock") == 1


def test_a_rust_program_with_a_shared_uniform_translates_to_rust(tmp_path):
    written = _translate(tmp_path, SHARED_UNIFORM, "rust")
    assert written.count("#[spirv(uniform, descriptor_set = 0, binding = 0)]") == 2


@pytest.mark.parametrize("target", ("vulkan", "directx", "metal", "opengl", "slang"))
def test_a_sampled_image_of_a_named_image_type_is_a_combined_sampler(tmp_path, target):
    assert _translate(tmp_path, COMBINED_IMAGE, target)


def test_the_type_of_a_sample_is_known(tmp_path):
    source = """use spirv_std::{Image2d, Sampler};
    #[spirv(fragment)]
    pub fn main_fs(uv: Vec2, #[spirv(descriptor_set = 1, binding = 0)] tex: &Image2d,
        #[spirv(descriptor_set = 1, binding = 1)] smp: &Sampler, out: &mut Vec4) {
        let base = tex.sample(*smp, uv);
        *out = base;
    }"""
    assert "var base: vec4<f32>" in _translate(tmp_path, source, "wgsl")
