"""Whole rust-gpu programs written the way Rust programmers write them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

LIFE = """#![no_std]
use spirv_std::{spirv, glam::*, memory::{Scope, Semantics}};
use spirv_std::arch::{atomic_i_add, workgroup_memory_barrier_with_group_sync};

pub struct Grid { dims: UVec2 }
impl Grid {
    pub fn index(&self, p: IVec2) -> Option<usize> {
        if p.cmplt(IVec2::ZERO).any() || p.x >= self.dims.x as i32 || p.y >= self.dims.y as i32 {
            None
        } else {
            Some((p.y as u32 * self.dims.x + p.x as u32) as usize)
        }
    }
}

#[repr(u32)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Cell { Dead = 0, Alive = 1 }
impl From<u32> for Cell {
    fn from(v: u32) -> Self { if v == 1 { Cell::Alive } else { Cell::Dead } }
}

#[spirv(compute(threads(8, 8, 1)))]
pub fn life(#[spirv(global_invocation_id)] id: UVec3, #[spirv(local_invocation_index)] li: usize,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] src: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] dst: &mut [u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] count: &mut u32,
    #[spirv(workgroup)] tally: &mut [u32; 64], #[spirv(PLACE)] dims: &UVec2) {
    let g = Grid { dims: *dims };
    let p = id.xy().as_ivec2();
    let mut n = 0u32;
    for dy in -1..=1 {
        for dx in -1..=1 {
            if dx == 0 && dy == 0 { continue; }
            if let Some(i) = g.index(p + ivec2(dx, dy)) { n += src[i]; }
        }
    }
    let Some(me) = g.index(p) else { return; };
    let next = match (Cell::from(src[me]), n) {
        (Cell::Alive, 2) | (_, 3) => Cell::Alive,
        _ => Cell::Dead,
    };
    dst[me] = next as u32;
    tally[li] = next as u32;
    unsafe { workgroup_memory_barrier_with_group_sync(); }
    if li == 0 {
        let mut s = 0;
        for t in tally.iter() { s += *t; }
        unsafe { atomic_i_add::<_, { Scope::Device as u32 }, { Semantics::NONE.bits() }>(count, s); }
    }
}
"""
SHADED = """#![no_std]
use spirv_std::{spirv, glam::{Mat4, Vec2, Vec3, Vec4, Vec4Swizzles}};
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Light { pub pos: Vec4, pub colour: Vec4 }
const MAX_LIGHTS: usize = 4;

#[spirv(vertex)]
pub fn main_vs(pos: Vec3, uv: Vec2, #[spirv(uniform, descriptor_set = 0, binding = 0)] view: &Mat4,
    #[spirv(position)] out_pos: &mut Vec4, out_world: &mut Vec3, out_uv: &mut Vec2) {
    *out_world = pos;
    *out_uv = uv;
    *out_pos = *view * pos.extend(1.0);
}

#[spirv(fragment)]
pub fn main_fs(world: Vec3, uv: Vec2,
    #[spirv(uniform, descriptor_set = 0, binding = 1)] lights: &[Light; MAX_LIGHTS], out: &mut Vec4) {
    let n = world.normalize();
    let n = n + Vec3::Y;
    let mut lo = Vec3::ZERO;
    for light in lights.iter() {
        let l = light.pos.truncate() - world;
        let d = l.length();
        let l = l / d;
        lo += light.colour.xyz() * (n.dot(l).max(0.0) / (d * d));
    }
    *out = lo.extend(uv.x);
}
"""
GLIDER = {(1, 0), (2, 1), (0, 2), (1, 2), (2, 2)}
UNIFORM = "uniform, descriptor_set = 0, binding = 3"


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_life_takes_a_step(tmp_path, target):
    cells = [int((i % 8, i // 8) in GLIDER) for i in range(64)]
    buffers = [("I", cells), ("I", [9] * 64), ("I", [100]), ("I", [8, 8, 0, 0])]
    _, stepped, count, _ = kernel_values(
        tmp_path, LIFE.replace("PLACE", UNIFORM), target, buffers, 1, suffix=".rs"
    )
    assert [i for i, cell in enumerate(stepped) if cell] == [8, 10, 17, 18, 25]
    assert list(count) == [105]


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.rs"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize(
    "target", ("metal", "directx", "vulkan", "opengl", "wgsl", "slang", "rust", "mojo")
)
def test_a_vector_is_pushed(tmp_path, target):
    assert _translate(tmp_path, LIFE.replace("PLACE", "push_constant"), target)


@pytest.mark.parametrize(
    "target", ("metal", "directx", "vulkan", "opengl", "wgsl", "slang", "rust", "mojo")
)
def test_a_lit_mesh(tmp_path, target):
    assert _translate(tmp_path, SHADED, target)


def test_a_local_keeps_the_type_of_the_one_it_hides(tmp_path):
    code = _translate(tmp_path, SHADED, "cgl")
    assert "vec3 l_ = (l / d);" in code
    assert "vec3 n_ = (n + vec3(0.0, 1.0, 0.0));" in code


def test_a_pushed_array_of_scalars_comes_back(tmp_path):
    source = """#![no_std]
use spirv_std::{spirv, glam::*};
#[repr(C)]
#[derive(Copy, Clone)]
pub struct Camera { pub origin: [f32; 3], pub fov: f32 }
#[spirv(compute(threads(1)))]
pub fn main_cs(#[spirv(push_constant)] camera: &Camera,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [Vec4]) {
    out[0] = Vec3::from(camera.origin).extend(camera.fov);
}
"""
    code = _translate(tmp_path, source, "rust")
    assert "pub origin: [f32; 3]," in code
    assert "#[spirv(push_constant)]" in code
