"""Rust input calls the operators a program implements for its own types, and resolves ``Self`` in their bodies."""

from __future__ import annotations

import struct

import pytest

import crosstl
from crosstl.backend.Rust.RustCrossGLCodeGen import RustToCrossGLConverter
from crosstl.backend.Rust.RustLexer import RustLexer
from crosstl.backend.Rust.RustParser import RustParser
from tests.test_backend.test_rust.test_rust_input_exact_semantics import float_kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words
from tools.coverage import validators

PROGRAM = """#![no_std]
use core::ops::{Add, AddAssign, Mul, Neg, Sub};
use spirv_std::glam::*;
use spirv_std::spirv;
#[derive(Clone, Copy)]
pub struct Ray { pub origin: Vec3, pub direction: Vec3 }
impl Ray {
    pub const UP: Self = Self { origin: Vec3::ZERO, direction: Vec3::Y };
    pub fn new(origin: Vec3, direction: Vec3) -> Self { Self { origin, direction } }
    fn at(&self, t: f32) -> Vec3 { self.origin + self.direction * t }
}
#[derive(Clone, Copy)]
pub struct Complex { re: f32, im: f32 }
impl Mul for Complex {
    type Output = Self;
    fn mul(self, r: Self) -> Self::Output {
        Complex { re: self.re * r.re - self.im * r.im, im: self.re * r.im + self.im * r.re }
    }
}
impl Mul<&Complex> for &Complex { type Output = Complex; fn mul(self, r: &Complex) -> Complex { (*self).mul(*r) } }
impl Mul<f32> for Complex { type Output = Complex; fn mul(self, r: f32) -> Complex { Self { re: self.re * r, im: self.im * r } } }
impl Mul<Complex> for f32 { type Output = Complex; fn mul(self, r: Complex) -> Complex { r * self } }
impl Add for Complex { type Output = Self; fn add(self, r: Self) -> Self { Self { re: self.re + r.re, im: self.im + r.im } } }
impl Sub for Complex { type Output = Self; fn sub(self, r: Self) -> Self { self + -r } }
impl Neg for Complex { type Output = Self; fn neg(self) -> Self { Self { re: -self.re, im: -self.im } } }
impl AddAssign for Complex { fn add_assign(&mut self, r: Self) { self.re += r.re; self.im += r.im; } }
impl PartialEq for Complex { fn eq(&self, r: &Self) -> bool { self.re == r.re && self.im == r.im } }
#[spirv(compute(threads(1)))]
pub fn main_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let r = Ray::new(Vec3::ONE, Vec3::X);
    outp[0] = r.at(fin[0]).x;
    outp[1] = Ray::UP.direction.y;
    let a = Complex { re: fin[0], im: 2.0 };
    let b = Complex { re: 3.0, im: fin[1] };
    let mut c = a * b + -a;
    outp[2] = c.re;
    outp[3] = c.im;
    c += 2.0 * b * 0.5;
    outp[4] = c.re;
    outp[5] = (&a * &b - c).im;
    outp[6] = if a == b { 1.0 } else { 2.0 };
    outp[7] = if a * b != b * a { 1.0 } else { 2.0 };
}
"""


def _expected(x, y):
    a, b = complex(x, 2.0), complex(3.0, y)
    c = a * b - a
    d = c + b
    return [1.0 + x, 1.0, c.real, c.imag, d.real, (a * b - d).imag, 2.0, 2.0]


def test_operators_compute_what_their_implementations_do(tmp_path):
    words = computed_words(tmp_path, PROGRAM, (0.5, -1.5), 8)
    values = struct.unpack("<8f", struct.pack("<8I", *words))
    assert list(values) == pytest.approx(_expected(0.5, -1.5))


@pytest.mark.parametrize(
    "target", ["glsl", "hlsl", "metal", "vulkan", "wgsl", "cuda", "hip", "rust"]
)
def test_a_program_with_operators_compiles(target):
    code = translate(PROGRAM, target)
    language = {"vulkan": "spirv"}.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code)
        assert verdict.accepted, verdict.log


def test_operand_types_choose_the_implementation():
    crossgl = translate(PROGRAM, "cgl")
    assert "Complex_add(Complex_mul(a, b), Complex_neg(a))" in crossgl
    assert "Complex_add_assign(c, Complex_mul(f32_mul(2.0, b), 0.5));" in crossgl
    assert "(!Complex_eq(Complex_mul(a, b), Complex_mul(b, a)))" in crossgl
    # A reference is imported as its value, so the implementation for references is the one for values.
    assert crossgl.count("Complex Complex_mul(Complex self, Complex r)") == 1
    assert "Self" not in crossgl


def test_builtin_operands_keep_the_operator():
    crossgl = translate(
        float_kernel(
            "    outp[i] = fin[i] * 2.0 + (Meters(fin[i]) * 3.0).0;",
            """#[derive(Clone, Copy)]
struct Meters(f32);
impl core::ops::Mul<f32> for Meters { type Output = Meters; fn mul(self, r: f32) -> Meters { Meters(self.0 * r) } }
""",
        ),
        "cgl",
    )
    assert "(fin[i] * 2.0)" in crossgl
    assert "Meters_mul(" in crossgl


MATRIX_IMPLS = """
#[derive(Clone, Copy)]
pub struct Rows { pub x: Vec3, pub y: Vec3 }
impl core::ops::Mul<Vec2> for Rows {
    type Output = Vec3;
    fn mul(self, v: Vec2) -> Vec3 { self.x * v.x + self.y * v.y }
}
impl core::ops::Mul<f32> for Rows {
    type Output = Rows;
    fn mul(self, s: f32) -> Rows { Rows { x: self.x * s, y: self.y * s } }
}
impl core::ops::Mul<Mat2> for Rows {
    type Output = Rows;
    fn mul(self, o: Mat2) -> Rows { Rows { x: self * o.x_axis, y: self * o.y_axis } }
}
"""


@pytest.mark.parametrize("target", ("metal", "vulkan", "wgsl", "slang"))
def test_an_implementation_that_calls_another_one_is_no_recursion(tmp_path, target):
    path = tmp_path / "rows.rs"
    path.write_text(
        "use spirv_std::glam::*;\nuse spirv_std::spirv;\n" + MATRIX_IMPLS + """
#[spirv(compute(threads(1)))]
pub fn main_cs(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let m = Rows { x: Vec3::new(1.0, 2.0, 3.0), y: Vec3::new(4.0, 5.0, 6.0) };
    let r = m * Mat2::from_cols(Vec2::new(1.0, 2.0), Vec2::new(3.0, 4.0)) * 2.0;
    o[0] = r.x.x;
}
"""
    )
    assert crosstl.translate(str(path), target, format_output=False)


def test_types_of_nested_operators_are_inferred_once():
    terms = "a.x_axis.x"
    for index in range(40):
        terms = f"({terms} + (a.y_axis.y * {index}.0))"
    source = MATRIX_IMPLS + f"pub fn total(a: Mat2) -> f32 {{ {terms} }}"
    ast = RustParser(RustLexer(source).tokenize()).parse()
    # Asking for each operand's type twice would take 2**40 steps.
    assert "39.0" in RustToCrossGLConverter().generate(ast)
