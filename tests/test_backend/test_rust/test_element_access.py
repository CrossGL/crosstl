"""Rust calls that name an element, and the spirv_std functions CrossGL has no built-in for."""

import struct

import pytest

from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words

KERNEL = """
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32],
) {
    let v = Vec3::new(a[0], a[1], a[2]);
    BODY
}
"""
MATRIX = "Mat4::from_cols(v.extend(1.0), v.extend(2.0), v.extend(3.0), v.extend(4.0))"
CASES = {
    "map": ("let r = v.map(|x| x * a[3]);", (10, 15, 20)),
    "insert": (
        "let k = a[0] as usize; let r = unsafe { vector_insert_dynamic(v, k, a[3]) };",
        (2, 3, 5),
    ),
    "unchecked": (
        "let k = a[0] as usize; let r = unsafe { Vec3::splat(*a.index_unchecked(k)) };",
        (4, 4, 4),
    ),
    "columns": (
        f"let m = {MATRIX}; let c = m.to_cols_array_2d(); let r = Vec4::from(c[2]).yzw();",
        (3, 4, 3),
    ),
    "checked": (
        "let i = IVec2::new(a[0] as i32, i32::MAX);"
        "let s = i.checked_add(IVec2::new(1, 1)); let t = i.checked_sub(IVec2::ONE);"
        "let r = Vec3::new(s.is_some() as u32 as f32, t.is_some() as u32 as f32, t.unwrap().x as f32);",
        (0, 1, 1),
    ),
}


def kernel(name):
    return KERNEL.replace(
        "BODY", CASES[name][0] + " o[0] = r.x; o[1] = r.y; o[2] = r.z;"
    )


@pytest.mark.parametrize("name", sorted(CASES))
def test_values(tmp_path, name):
    words = computed_words(tmp_path, kernel(name), [2.0, 3.0, 4.0, 5.0], 3)
    assert struct.unpack("<3f", struct.pack("<3I", *words)) == CASES[name][1]


@pytest.mark.parametrize("name", sorted(CASES))
@pytest.mark.parametrize("target", ["directx", "vulkan", "metal", "cuda", "wgsl"])
def test_translates(target, name):
    assert translate(kernel(name), target)


FRAGMENT = """
use spirv_std::arch::*;
use spirv_std::glam::*;
use spirv_std::{spirv, Image, RuntimeArray, Sampler};
#[spirv(fragment)]
pub fn main(
    #[spirv(input_attachment_index = 0, descriptor_set = 0, binding = 8)] u: &Image!(subpass, type=f32, sampled=false),
    #[spirv(descriptor_set = 0, binding = 3)] t: &RuntimeArray<Image!(2D, type=f32, sampled)>,
    #[spirv(descriptor_set = 0, binding = 4)] s: &Sampler,
    color: &mut Vec4,
) {
    if u.read_subpass(IVec2::ZERO).x > 0.5 { demote_to_helper_invocation(); }
    *color = unsafe { t.index(1) }.sample_by_lod(*s, Vec2::ZERO, 0.0);
}
"""


def test_subpass_reads_demotion_and_texture_arrays():
    text = parse_and_generate(FRAGMENT)
    assert "subpassLoad(u)" in text
    assert "discard;" in text
    assert "t[1]" in text
    glsl = translate(FRAGMENT, "opengl")
    assert "texelFetch(u, ivec2(gl_FragCoord.xy), 0)" in glsl
    assert "discard;" in glsl
