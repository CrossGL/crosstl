"""Rust ``for`` loops over arrays and slices are imported as index loops over their elements."""

import re

import pytest

import crosstl
from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_codegen import parse_and_generate

TARGETS = [
    "opengl",
    "directx",
    "vulkan",
    "wgsl",
    "slang",
    "rust",
    "cuda",
    "hip",
    "mojo",
]
SHADER = """
use spirv_std::spirv;

#[derive(Copy, Clone)]
struct P { a: f32, b: u32 }

fn total(xs: &[f32; 4]) -> f32 { let mut s = 0.0f32; for x in xs { s += *x; } s }

#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] i: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32],
) {
    let mut a = [i[0], i[1], i[2], i[3]];
    for v in &mut a { *v += 1.0; }
    let mut acc = total(&a);
    let mut m = [[i[0], i[1]], [i[2], i[3]], [1.0, 2.0]];
    for row in m.iter_mut() { for v in row.iter_mut() { *v += 0.5; } }
    let mut ps = [P { a: i[0], b: 1 }, P { a: i[1], b: 2 }];
    for (k, p) in ps.iter_mut().enumerate().skip(1) { p.a *= 2.0; p.b += k as u32; }
    for P { a, b } in ps { acc += a * b as f32; }
    for (x, y) in i.iter().rev().skip(1).step_by(2).zip(m[0].iter()) { acc += x * y; }
    for (k, x) in (2..).zip(a.iter()) { acc += k as f32 * x; }
    o[0] = acc;
}
"""


def flat(source):
    return re.sub(r"\s+", " ", parse_and_generate(source))


def body(statements, parameters="q: [f32; 3], mut t: [f32; 4], s: &[f32]"):
    return flat(
        f"fn f({parameters}) -> f32 {{ let mut acc = 0.0f32; {statements} acc }}"
    )


LOOP = "for (int _for_index_0 = 0; _for_index_0 < {0}; _for_index_0++) {{ "


@pytest.mark.parametrize(
    "iterator, count, item",
    [
        ("q", "3", "q[_for_index_0]"),
        ("&q", "3", "q[_for_index_0]"),
        ("q.iter().copied()", "3", "q[_for_index_0]"),
        ("q.iter().rev()", "3", "q[(2 - _for_index_0)]"),
        ("q.iter().skip(1)", "2", "q[(_for_index_0 + 1)]"),
        ("q.iter().skip(5)", "0", "q[(_for_index_0 + 5)]"),
        ("q.iter().take(2)", "2", "q[_for_index_0]"),
        ("q.iter().take(9)", "3", "q[_for_index_0]"),
        ("q.iter().step_by(2)", "2", "q[(_for_index_0 * 2)]"),
        ("q.iter().rev().skip(1)", "2", "q[(2 - (_for_index_0 + 1))]"),
        ("q.iter().skip(1).rev()", "2", "q[((1 - _for_index_0) + 1)]"),
        ("s", "s.length()", "s[_for_index_0]"),
    ],
)
def test_an_iterator_is_a_loop_over_an_index(iterator, count, item):
    result = body(f"for x in {iterator} {{ acc += x; }}")
    assert f"{LOOP.format(count)}float x = {item}; acc += x; }}" in result


def test_a_mutable_reference_writes_the_element():
    for iterator in ("t.iter_mut()", "&mut t"):
        result = body(f"for x in {iterator} {{ *x *= 2.0; }}")
        assert f"{LOOP.format(4)}t[_for_index_0] *= 2.0; }}" in result


def test_zip_ends_with_the_shorter_side():
    result = body("for (x, y) in t.iter_mut().zip(q.iter()) { *x += y; }")
    assert (
        f"{LOOP.format(3)}float y = q[_for_index_0]; t[_for_index_0] += y; }}" in result
    )


def test_enumerate_counts_the_items_it_is_given():
    result = body("for (i, x) in q.iter().skip(1).enumerate() { acc += x * i as f32; }")
    assert "for (int i = 0; i < 2; i++) { float x = q[(i + 1)];" in result
    result = body("for (i, x) in q.iter().enumerate().skip(1) { acc += x * i as f32; }")
    assert "uint i = uint((_for_index_0 + 1)); float x = q[(_for_index_0 + 1)];" in (
        result
    )


def test_an_array_that_the_body_changes_is_copied():
    result = body("for x in t { t[3] = 0.0; acc += x; }")
    assert "float _for_iterable_0[4] = t; " in result
    assert "float x = _for_iterable_0[_for_index_0]; t[3] = 0.0;" in result


def test_an_array_expression_is_evaluated_once():
    result = body("for x in [acc, 2.0] { acc += x; }")
    assert "float _for_iterable_0[2] = {acc, 2.0}; " in result


def test_the_rows_of_a_nested_array_are_arrays():
    result = flat(
        "fn f(m: [[f32; 2]; 3]) -> f32 { let mut a = 0.0f32; for r in m { for x in r { a += x; } } a }"
    )
    assert "float r[2] = m[_for_index_0]; " in result
    assert "_for_index_1 < 2; _for_index_1++) { float x = r[_for_index_1];" in result


def test_a_loop_variable_hides_a_local_of_its_name():
    result = flat("""
        fn f(n: u32) -> u32 {
            let k = n; let k = k + 1; let mut s = 0u32;
            for k in 0..3 { s += k; }
            for n in n..9 { s += n; }
            s + k
        }
        """)
    assert "for (int k_1 = 0; k_1 < 3; k_1++) { s += k_1; }" in result
    loop = re.search(
        r"for \(int (\w+) = (\w+); \1 < 9; \1\+\+\) { s \+= (\w+); }", result
    )
    assert loop[1] == loop[3] != loop[2]


@pytest.mark.parametrize("adapter", ["windows(2)", "iter().flat_map(|x| f(x))"])
def test_other_adapters_are_refused(adapter):
    with pytest.raises(RustImportRefused, match=adapter.split("(")[-2].split(".")[-1]):
        body(f"for x in s.{adapter} {{ acc += 1.0; }}")


@pytest.mark.parametrize("target", TARGETS)
def test_loops_translate(tmp_path, target):
    path = tmp_path / "loops.rs"
    path.write_text(SHADER)
    crosstl.translate(str(path), backend=target, format_output=False)
