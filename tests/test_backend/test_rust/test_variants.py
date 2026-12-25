"""``Option``, ``Result`` and enumerations with data are imported as structures with a tag and their members."""

import pytest

import crosstl
from crosstl.translator.semantics.declared_functions import UndeclaredFunctionError
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_tuples import TARGETS, flat

VARIANTS = """
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[derive(Clone, Copy, PartialEq)]
enum Shape { Ball(Vec3, f32), Plane { n: Vec3, d: f32 }, Empty }
impl Shape {
    fn grow(&mut self, by: f32) {
        match self { Shape::Ball(_, r) => *r += by, Self::Plane { d, .. } => *d -= by, Shape::Empty => {} }
    }
    fn size(&self) -> f32 {
        match *self { Shape::Ball(_, r) => r, Shape::Plane { n, d } => n.y * d, Self::Empty => -1.0 }
    }
}
fn pick(i: u32) -> Shape {
    match i { 0 => Shape::Ball(Vec3::ONE, 2.0), 1 => Shape::Plane { n: Vec3::Y, d: 1.0 }, _ => Shape::Empty }
}
fn root(x: f32) -> Option<f32> { if x < 0.0 { None } else { Some(x.sqrt()) } }
fn check(x: f32) -> Result<f32, u32> { if x > 1.0 { Err(3) } else { Ok(x * 0.5) } }
fn both(x: f32) -> Result<f32, u32> { let a = check(x)?; let b = check(a + 0.6)?; Ok(a + b) }
fn chain(x: f32) -> Option<f32> { let r = root(x)?; root(r - 1.0).map(|v| v + r) }
fn first(v: f32) -> f32 { let Some(r) = root(v) else { return -7.0; }; r + 1.0 }
fn pair(x: f32) -> Option<(f32, u32)> { if x > 0.5 { Some((x, 4)) } else { None } }
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32], #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32]) {
    for i in 0..3 {
        let v = x[i];
        let k = i * 12;
        let mut s = pick(i as u32);
        s.grow(0.25);
        o[k] = s.size();
        o[k + 1] = match both(v) { Ok(a) => a, Err(e) => e as f32 };
        o[k + 2] = chain(v).unwrap_or(-3.0);
        o[k + 3] = first(v) + root(v).map_or(0.5, |t| t * 3.0);
        let mut best = None;
        for j in 0..3 {
            let c = x[j];
            if best.map_or(true, |b| c < b) { best = Some(c); }
        }
        o[k + 4] = best.unwrap();
        o[k + 5] = if let Some((a, n)) = pair(v) { a * n as f32 } else { 0.0 };
        let q = root(v).filter(|t| *t > 1.0).or(Some(9.0));
        o[k + 6] = q.unwrap_or_default();
        o[k + 7] = both(v).ok().unwrap_or_else(|| v - 1.0);
        o[k + 8] = check(v).map_err(|e| e + 1).unwrap_or_else(|e| e as f32);
        o[k + 9] = if root(v).is_some_and(|t| t > 0.5) { 1.0 } else { 2.0 } + if pick(i as u32) == Shape::Empty { 4.0 } else { 0.0 };
        o[k + 10] = match (root(v), pair(v)) { (Some(a), Some((b, _))) => a + b, (None, _) => -1.0, _ => -2.0 };
        let mut z = root(v);
        if let Some(t) = &mut z { *t += 10.0; }
        o[k + 11] = match z { Some(t) if t > 11.0 => t, Some(t) => -t, None => 0.0 } + if z == None { 100.0 } else { 0.0 };
    }
}
"""
PATTERNS = """
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[derive(Clone, Copy)]
struct P { x: f32, y: Vec2 }
struct W(f32, u32);
fn mk(v: f32) -> P { P { x: v, y: Vec2::new(v, v + 1.0) } }
fn step(v: f32) -> Result<(), u32> { if v > 1.0 { return Err(v as u32); } Ok(()) }
fn run(v: f32) -> Result<f32, u32> { step(v)?; Ok(v * 2.0) }
fn deep(v: Option<Option<f32>>) -> f32 { match v { Some(Some(a)) => a, Some(None) => 1.0, None => 2.0 } }
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [f32], #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32]) {
    for i in 0..3 {
        let v = x[i];
        let k = i * 10;
        let P { x: a, y } = mk(v);
        o[k] = a + y.y;
        let W(b, n) = W(v * 2.0, 3);
        o[k + 1] = b * n as f32;
        let [p, .., q] = [v, 2.0, v * 3.0];
        o[k + 2] = p - q;
        o[k + 3] = match run(v) { Ok(r) => r, Err(e) => -(e as f32) };
        o[k + 4] = deep(if v < 0.0 { None } else if v < 1.0 { Some(None) } else { Some(Some(v)) });
        let mut it = 0;
        let mut cur = Some(v);
        while let Some(c) = cur {
            it += 1;
            cur = if c > 0.0 { Some(c - 1.0) } else { None };
        }
        o[k + 5] = it as f32;
        let r: Option<Vec3> = (v > 0.0).then(|| Vec3::splat(v));
        o[k + 6] = r.unwrap_or(Vec3::Y).y;
        o[k + 7] = matches!(cur, None) as u32 as f32 + if step(v).is_err() { 5.0 } else { 0.0 };
        o[k + 8] = Some(v).map(f32::abs).unwrap_or(0.0);
        let mut slot: Option<f32> = None;
        if i == 1 { slot = Some(8.0); }
        if let Some(mut z) = slot { z += 1.0; o[k + 9] = z + slot.unwrap(); }
    }
}
"""
CHECKED = """
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &mut [i32], #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [i32]) {
    for i in 0..6 {
        let a = x[i * 2];
        let b = x[i * 2 + 1];
        let (c, d) = (a as u32, b as u32);
        let k = i * 14;
        o[k] = a.checked_add(b).unwrap_or(77);
        o[k + 1] = a.checked_sub(b).unwrap_or(77);
        o[k + 2] = a.checked_mul(b).unwrap_or(77);
        o[k + 3] = a.checked_div(b).unwrap_or(77);
        o[k + 4] = a.checked_rem(b).unwrap_or(77);
        o[k + 5] = a.checked_neg().unwrap_or(77);
        o[k + 6] = c.checked_add(d).unwrap_or(77) as i32;
        o[k + 7] = c.checked_sub(d).unwrap_or(77) as i32;
        o[k + 8] = c.checked_mul(d).unwrap_or(77) as i32;
        o[k + 9] = c.checked_div(d).unwrap_or(77) as i32;
        o[k + 10] = c.checked_rem(d).unwrap_or(77) as i32;
        o[k + 11] = a.checked_shl(d).unwrap_or(77);
        o[k + 12] = a.checked_abs().unwrap_or(77);
        o[k + 13] = Vec3::splat(b as f32).try_normalize().map_or(-1, |v| (v.x * 100.0) as i32);
    }
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source", [VARIANTS, PATTERNS, CHECKED], ids=["variants", "patterns", "checked"]
)
def test_variants_translate(tmp_path, source, target):
    path = tmp_path / "variants.rs"
    path.write_text(source)
    assert crosstl.translate(str(path), backend=target)


def test_each_type_is_one_structure():
    result = flat(VARIANTS)
    assert result.count("struct Option_float { bool is_some; float value; }") == 1
    assert (
        result.count(
            "struct Result_float_uint { bool is_ok; float value; uint error; }"
        )
        == 1
    )
    assert "struct Shape { uint variant;" in result
    assert "Option<" not in result and "Result<" not in result
    assert "unwrap_Some" not in result and "auto " not in result


def test_a_method_that_writes_through_a_match_writes_the_member():
    result = flat("""
        enum Shape { Ball(f32), Empty }
        fn grow(s: &mut Shape, by: f32) {
            match s { Shape::Ball(r) => *r += by, Shape::Empty => {} }
        }
    """)
    assert "void grow(inout Shape s, float by)" in result
    assert "s.Ball_0 += by;" in result


def test_closures_run_only_for_the_variant_they_read():
    result = flat("""
        fn root(x: f32) -> Option<f32> { if x < 0.0 { None } else { Some(x.sqrt()) } }
        fn f(x: f32) -> f32 { root(x).map(|v| v + 1.0).unwrap_or(2.0) }
        fn g(x: f32) -> f32 { root(x).map(f32::abs).unwrap_or(0.0) }
    """)
    assert "lambda" not in result and "auto " not in result
    assert "Option_float_unwrap_or(" in result
    assert "abs(" in result


def test_the_try_operator_returns_the_error():
    result = flat("""
        fn check(x: f32) -> Result<(), u32> { if x > 1.0 { return Err(3); } Ok(()) }
        fn f(x: f32) -> Result<f32, u32> { check(x)?; Ok(x * 2.0) }
    """)
    assert "struct Result_unit_uint { bool is_ok; uint error; }" in result
    assert "return Result_float_uint(true, (x * 2.0), 0u);" in result
    assert "return Result_float_uint(false, 0.0, " in result


def test_let_else_leaves_before_its_bindings():
    result = flat("""
        fn next(x: f32) -> Option<Result<f32, f32>> {
            if x > 0.0 { Some(Ok(x)) } else { None }
        }
        fn f(x: Option<f32>) -> f32 { let Some(v) = x else { return 0.0; }; v }
        fn g(x: f32) -> f32 {
            let Some(Ok(v) | Err(v)) = next(x) else { return 0.0; };
            v
        }
    """)
    assert (
        "if (!(_rust_match_subject_0.is_some)) { return 0.0; } "
        "float v = _rust_match_subject_0.value; return v;"
    ) in result
    assert "float v; bool _rust_match_matched_0 = false;" in result


def test_irrefutable_patterns_of_structures_bind_their_members():
    result = flat(PATTERNS)
    assert "is_W(" not in result and "unwrap_W" not in result
    assert "float a = _rust_match_subject_" in result


def test_a_match_or_an_if_can_be_an_operand():
    result = flat("""
        fn f(k: i32) -> i32 {
            let a = match k { 0 => 1, _ => 2 } + 3;
            let s = if k > 0 { 1 } else { 2 } + 3;
            return match k { 0 => a, _ => 5 } + s;
        }
    """)
    assert "int a = (" in result
    assert "+ 3)" in result
    assert "+ s)" in result


def test_a_match_that_starts_a_statement_is_not_an_operand():
    result = flat("""
        fn f(k: i32, x: &mut i32) {
            match k { 0 => { *x = 1; } _ => {} }
            *x += 2;
        }
    """)
    assert "x += 2;" in result


def test_a_let_of_a_match_is_declared_with_its_type():
    result = flat("""
        fn f(k: u32) -> f32 {
            let s = match k { 0 => 1.0, 1 => 2.0, _ => 3.0 };
            s
        }
    """)
    assert "float s;" in result


def test_errors_of_different_types_stay_refused(tmp_path):
    path = tmp_path / "errors.rs"
    path.write_text("""
        use spirv_std::spirv;
        fn a(x: f32) -> Result<f32, u32> { Ok(x) }
        fn b(x: f32) -> Result<f32, i32> { let v = a(x)?; Ok(v) }
        #[spirv(compute(threads(1)))]
        pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
            o[0] = b(o[1]).unwrap_or(1.0);
        }
    """)
    with pytest.raises(UndeclaredFunctionError, match="is_Err"):
        crosstl.translate(str(path), backend="opengl")
    assert parse_and_generate(path.read_text())
