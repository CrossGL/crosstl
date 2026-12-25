"""Rust structure expressions that take fields from another structure, and lengths of buffers in iterator chains."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

UPDATES = """
use spirv_std::spirv;
#[derive(Copy, Clone, Default)]
pub struct Pair { pub k: [u32; 2], pub t: (f32, u32) }
#[derive(Copy, Clone, Default)]
pub struct P { pub a: f32, pub b: f32, pub i: Pair }
type Q = P;
impl P {
    const BASE: P = P { a: 3.0, b: 4.0, i: Pair { k: [1, 2], t: (0.5, 9) } };
    fn new(a: f32) -> Self { P { a, ..Default::default() } }
    fn with(&self, b: f32) -> Self { Self { b, ..*self } }
}
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32]) {
    let q = P { b: 7.0, ..P::default() };
    let r = Q { b: 5.0, ..P::new(2.0) };
    let s = r.with(6.0);
    let t = P { a: 1.0, ..P::BASE };
    let mut u = P { a: 8.0, b: 9.0, ..t };
    u = P { a: u.b, b: u.a, ..u };
    out[0] = q.a + q.b; out[1] = r.a + r.b; out[2] = s.a + s.b; out[3] = t.a + t.b + t.i.t.0 + t.i.k[1] as f32;
    out[4] = u.a; out[5] = u.b; out[6] = u.i.t.1 as f32;
}
"""
LENGTHS = """
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] n: &[u32],
            #[spirv(storage_buffer, descriptor_set = 0, binding = 2)] out: &mut [f32]) {
    for (i, x) in a.iter().enumerate().take(n[0] as usize) { out[0] += *x * i as f32; }
    for x in a.iter().skip(1) { out[1] += *x; }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_fields_come_from_the_other_structure(tmp_path, target):
    result = kernel_values(tmp_path, UPDATES, target, [("f", [0.0] * 7)], 1, ".rs")
    assert result[0] == [7.0, 7.0, 8.0, 7.5, 9.0, 8.0, 9.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_iterator_ends_with_the_buffer(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0]), ("I", [9]), ("f", [0.0, 0.0])]
    result = kernel_values(tmp_path, LENGTHS, target, buffers, 1, ".rs")
    assert result[-1] == [8.0, 5.0]


def _translated(tmp_path, source, target, suffix=".rs"):
    path = tmp_path / f"s{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("metal", "opencl", "cuda", "hip", "mojo"))
def test_the_other_targets_take_them(tmp_path, target):
    assert ".." not in _translated(tmp_path, UPDATES, target)
    assert ".length()" not in _translated(tmp_path, LENGTHS, target)


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_a_buffer_length_is_an_integer(tmp_path, target):
    source = """shader s { compute {
      void main(StructuredBuffer<float> a @ set(0) @ binding(0), RWStructuredBuffer<int> n @ set(0) @ binding(1)) {
        n[0] = min(a.length(), 4);
      } } }"""
    code = _translated(tmp_path, source, target, ".cgl")
    assert "min(int(a_length[0]), 4)" in code and "fminf" not in code


def test_an_update_of_an_unknown_structure_is_refused(tmp_path):
    source = UPDATES.replace("Q { b: 5.0", "Other { b: 5.0")
    with pytest.raises(Exception, match="structure update of 'Other'"):
        _translated(tmp_path, source, "metal")
