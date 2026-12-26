"""Rust items inside modules, the provided items of traits and patterns that hide the value they take apart."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

MODULES = """
#![no_std]
use spirv_std::glam;
#[cfg(not(target_arch = "spirv"))]
mod host {
    use std::vec::Vec;
    pub fn make() -> Vec<f32> {
        Vec::new()
    }
}
mod kinds {
    #[derive(Copy, Clone, PartialEq)]
    #[repr(u32)]
    pub enum Kind {
        Round = 1,
        Flat = 2,
    }
    pub trait Shape {
        fn area(&self) -> f32;
        fn half(&self) -> f32 {
            self.area() * 0.5
        }
    }
}
mod noise {
    use super::kinds::{
        Kind::{self, *},
        Shape as Outline,
    };
    const SEED: u32 = 7;
    fn hash(x: u32) -> u32 {
        x * SEED
    }
    pub fn value(x: u32) -> u32 {
        let hash = hash(x);
        hash + 1
    }
    pub struct Square {
        pub side: f32,
        pub kind: Kind,
    }
    impl Outline for Square {
        fn area(&self) -> f32 {
            self.side * self.side
        }
    }
    impl Square {
        pub const UNIT: f32 = 4.0;
        pub fn new(side: f32) -> Self {
            Self { side, kind: Flat }
        }
    }
    pub fn is_flat(s: &Square) -> bool {
        match s.kind {
            Round => false,
            Flat => true,
        }
    }
}
const SEED: u32 = 100;
fn hash(x: u32) -> u32 {
    x + SEED
}
pub mod shaders {
    use crate::kinds::*;
    use crate::{
        hash,
        noise::{self, Square},
    };
    use glam::Vec4;
    use spirv_std::spirv;
    #[spirv(compute(threads(1)))]
    pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
        let s = Square::new(3.0);
        let v = Vec4::splat(1.0)
            + glam::vec4(1.0, 0.0, 0.0, 0.0)
            + spirv_std::glam::Vec4::new(1.0, 0.0, 0.0, 0.0);
        o[0] = noise::value(2) as f32;
        o[1] = hash(2) as f32;
        o[2] = s.area() + s.half() + v.x;
        o[3] = if noise::is_flat(&s) && s.kind == Kind::Flat {
            Square::UNIT
        } else {
            0.0
        };
    }
}
"""
TRAITS = """
use spirv_std::spirv;
trait Op<T> {
    const START: u32 = 5;
    const K: u32;
    fn go(&self, x: T) -> T;
    fn twice(&self, x: T) -> T {
        let y: T = self.go(x);
        self.go(y)
    }
    fn sum() -> u32 {
        Self::START + Self::K
    }
    fn with(self, k: u32) -> Self
    where
        Self: Sized,
    {
        self
    }
}
struct Add(u32);
struct Mul {
    f: f32,
}
impl Op<u32> for Add {
    const K: u32 = 1;
    fn go(&self, x: u32) -> u32 {
        x + self.0
    }
}
impl Op<f32> for Mul {
    const K: u32 = 2;
    const START: u32 = 9;
    fn go(&self, x: f32) -> f32 {
        x * self.f
    }
    fn twice(&self, x: f32) -> f32 {
        x
    }
}
fn all<O: Op<u32>>(o: &O, x: u32) -> u32 {
    o.twice(x) + O::sum()
}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [u32]) {
    let a = Add(3);
    let m = Mul { f: 2.0 };
    o[0] = a.twice(1);
    o[1] = m.twice(4.0) as u32;
    o[2] = Add::sum() + Mul::sum() + <Add as Op<u32>>::K + <Mul as Op<f32>>::sum();
    o[3] = all(&a, 2);
    o[4] = Add(4).with(1).go(2);
}
"""
PATTERNS = """
use spirv_std::spirv;
#[derive(Copy, Clone)]
struct P {
    x: f32,
    y: f32,
}
#[derive(Copy, Clone)]
enum E {
    A(f32),
    B(u32),
    C { v: [f32; 2] },
}
fn f(x: Option<P>, p: P) -> f32 {
    let r = if let Some(P { x, y }) = x { x + y } else { 0.0 };
    let P { x: p, y } = p;
    let n = Some(p);
    let Some(n) = n else {
        return 0.0;
    };
    let t = (n, y);
    let (t, u) = t;
    match n {
        p if p > 100.0 => p,
        n => n + r + p + t + u,
    }
}
fn g(e: E) -> f32 {
    let k = match e {
        E::A(e) => e,
        E::B(e) => e as f32 * 2.0,
        E::C { v: e } => e[0] + e[1],
    };
    k + 1.0
}
#[spirv(compute(threads(1)))]
pub fn k(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let x = o[0];
    {
        let x = x * 2.0;
        o[1] = x;
    }
    let y = match x {
        x if x < 0.5 => x,
        x => x + 4.0,
    };
    let x = Some(P { x, y });
    o[2] = y;
    o[3] = f(x, P { x: 1.5, y: 2.5 });
    o[4] = g(E::A(1.0)) + g(E::B(3)) + g(E::C { v: [4.0, 5.0] });
    let mut x = x;
    while let Some(v) = x {
        o[5] += v.x;
        x = if v.x > 3.0 {
            Some(P {
                x: v.x - 1.0,
                y: 0.0,
            })
        } else {
            None
        };
    }
    if let Some(x) = x {
        o[6] = x.y;
    } else {
        o[6] = 7.0;
    }
}
"""
CHOICE = """
#[repr(u32)]
#[derive(Copy, Clone)]
pub enum Kind { Low = 0, Mid = 1, High = 2 }
fn color(k: Kind) -> [f32; 2] {
    match k { Kind::Low => [1.0, 2.0], Kind::Mid => [3.0, 4.0], Kind::High => [5.0, 6.0] }
}
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let k = if o[0] > 1.0 { Kind::High } else { Kind::Mid };
    let (a, b) = (color(k), match k { Kind::Low => 1.0, Kind::Mid => 2.0, Kind::High => 3.0 });
    o[0] = a[0] + a[1] + b;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source,buffer,expected",
    [
        (MODULES, ("f", [0.0] * 4), [15.0, 102.0, 16.5, 4.0]),
        (TRAITS, ("I", [0] * 5), [7, 4, 29, 14, 6]),
        (PATTERNS, ("f", [2.0] + [0.0] * 6), [2.0, 4.0, 6.0, 15.0, 19.0, 2.0, 7.0]),
        (CHOICE, ("f", [2.0]), [14.0]),
    ],
    ids=["modules", "traits", "patterns", "choice"],
)
def test_values(tmp_path, source, buffer, expected, target):
    values = kernel_values(tmp_path, source, target, [buffer], 1, suffix=".rs")
    assert values[0] == expected


def test_modules_keep_the_names_of_the_crate_root(tmp_path):
    source = tmp_path / "modules.rs"
    source.write_text(MODULES, encoding="utf-8")
    written = crosstl.translate(str(source), backend="cgl")
    assert "uint noise_hash(uint x)" in written
    assert "uint hash(uint x)" in written
    # Host code is not part of the shader.
    assert "make" not in written


def test_the_last_arm_of_a_match_is_the_default(tmp_path):
    """Rust's matches are exhaustive, and Slang, Rust and Mojo want a value on every path."""
    source = tmp_path / "choice.rs"
    source.write_text(CHOICE, encoding="utf-8")
    written = crosstl.translate(str(source), backend="cgl")
    assert written.count("default:") == 2
    assert "case Kind::High:" not in written
