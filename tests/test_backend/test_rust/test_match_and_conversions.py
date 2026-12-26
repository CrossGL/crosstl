"""Rust's ``match`` as ``if`` and ``else``, traits of number types, and ``from`` and ``into``, with their values."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl")
KERNEL = """#![no_std]
use spirv_std::{{spirv, glam::*}};
{items}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {{
{body}
}}
"""

MATCH = KERNEL.format(
    items="""
#[derive(Clone, Copy)] struct Hit { t: f32, id: u32 }
fn hit(o: &[f32], i: usize) -> Option<Hit> {
    if o[i] > 2.0 { Some(Hit { t: o[i], id: i as u32 }) } else { None }
}
fn pick(o: &[f32], i: usize) -> f32 {
    match hit(o, i) {
        Some(h) if h.t > 9.0 => 100.0,
        Some(Hit { id, t }) => t * id as f32,
        None => 5.0,
    }
}
fn quadrant(x: f32, y: f32) -> f32 {
    let r = match (x > 1.0, y > 1.0) { (true, true) => 1.0, (true, false) => 2.0, (false, _) => 3.0 };
    r
}
""",
    body="""
    let first = if let Some(Hit { t, .. }) = hit(o, 0) { t + 1.0 } else { -1.0 };
    let (a, b, c) = (pick(o, 1), pick(o, 2), pick(o, 3));
    let (p, q, r) = (quadrant(2.0, a), quadrant(2.0, -a), quadrant(0.0, a));
    let mut only = 0.0;
    if let Some(h) = hit(o, 1) { only = h.t; }
    o[0] = first; o[1] = a; o[2] = b; o[3] = c; o[4] = p; o[5] = q; o[6] = r; o[7] = only;
""",
)


@pytest.mark.parametrize("target", TARGETS)
def test_arms_give_the_same_values_when_joined(tmp_path, target):
    (values,) = kernel_values(
        tmp_path, MATCH, target, [("f", [3, 4, 10, 1, 0, 0, 0, 0])], 1, suffix=".rs"
    )
    assert values == [4, 4, 100, 5, 1, 2, 3, 4]


def test_arms_without_guards_need_no_flag(tmp_path):
    path = tmp_path / "kernel.rs"
    path.write_text(MATCH)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    # Only the match with a guard keeps the flag, and joins the arms behind the guard.
    flags = {
        word for word in code.replace("!", " ").split() if "_rust_match_matched" in word
    }
    assert len({flag.strip("();") for flag in flags}) == 1
    assert "else if" in code


@pytest.mark.parametrize("target", ["rust", "mojo"])
def test_an_output_that_a_path_leaves_out_has_a_value(tmp_path, target):
    path = tmp_path / "shader.frag"
    path.write_text(
        "#version 450\nlayout(location=0) in vec2 u; layout(location=0) out vec4 c;\n"
        "void main() { if (u.x > 0.5) c = vec4(1.0); else if (u.y > 0.5) c = vec4(u, 0.0, 1.0); }"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    declared = next(
        line
        for line in code.splitlines()
        if line.strip().startswith(("let mut c:", "var c:"))
    )
    assert "=" in declared


NUMBERS = KERNEL.format(
    items="""
pub trait Key { fn key(&self, shift: u32) -> usize; fn twice(self) -> Self; }
impl Key for u32 {
    fn key(&self, shift: u32) -> usize { ((*self >> shift) & 0xF) as usize }
    fn twice(self) -> Self { self * 2 }
}
impl Key for f32 {
    fn key(&self, shift: u32) -> usize { *self as usize + shift as usize }
    fn twice(self) -> Self { self * 2.0 }
}
trait Luma { fn luma(self) -> f32; }
impl Luma for Vec3 { fn luma(self) -> f32 { self.dot(vec3(0.5, 0.25, 0.25)) } }
#[derive(Clone, Copy)] struct Pair { a: f32, b: f32 }
impl From<f32> for Pair { fn from(v: f32) -> Self { Pair { a: v, b: v * 2.0 } } }
fn sum(p: Pair) -> f32 { p.a + p.b }
fn number(b: bool) -> u32 { b.into() }
""",
    body="""
    let n = o[0] as u32;
    let pair: Pair = o[1].into();
    let place: Vec2 = (o[1], o[2]).into();
    o[0] = (n.key(4) + 1.5f32.key(2)) as f32;
    o[3] = n.twice() as f32 + o[1].twice() + vec3(o[2], 1.0, 3.0).luma();
    o[4] = sum(pair) + sum(o[2].into()) + place.y;
    o[5] = (number(n > 3) + u32::from(n > 300)) as f32 + f32::from(3u16);
""",
)


@pytest.mark.parametrize("target", TARGETS)
def test_traits_and_conversions_of_numbers(tmp_path, target):
    (values,) = kernel_values(
        tmp_path, NUMBERS, target, [("f", [0x25, 3, 2, 0, 0, 0])], 1, suffix=".rs"
    )
    assert values == [2 + 3, 3, 2, 74 + 6 + 2, 9 + 6 + 2, 1 + 3]
