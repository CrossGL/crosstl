"""Structure literals evaluate their values in the order in which they are written."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

CROSSGL = """shader main {
    struct Pair { int a; int b; vec2 c; };
    struct Two { Pair pair; int last; };
    RWStructuredBuffer<int> o @binding(0);
    int step(inout int x) { x += 1; return x; }
    int twice(int x) { return x * 2; }
    compute {
        void main() {
            int v = o[0];
            let p = Pair { c: vec2(v, 1), b: step(v), a: v * 10 };
            o[0] = int(p.c.x) * 100 + p.a + p.b;
            let two = Two { last: step(v), pair: Pair { b: step(v), a: v, c: vec2(v++) } };
            o[1] = two.pair.a * 1000 + two.pair.b * 100 + int(two.pair.c.x) * 10 + two.last;
            for (int i = 0; i < 2; ++i) {
                o[2 + i] = Pair { b: v, a: step(v), c: vec2(0.0) }.b;
            }
            o[4] = Pair { b: twice(v), a: v, c: vec2(0.0) }.b;
        }
    }
}
"""
RUST = """#![no_std]
use spirv_std::spirv;

struct Pair { a: i32, b: i32 }

fn bump(x: &mut i32) -> i32 { *x += 1; *x }

#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [i32]) {
    let mut v = o[0];
    let p = Pair { b: bump(&mut v), a: v };
    o[1] = p.a * 10 + p.b;
}
"""
CALLS = """shader main {
    struct Pair { int a; int b; vec2 c; };
    RWStructuredBuffer<int> o @binding(0);
    Pair pair(int a, int b, vec2 c) { return Pair(a, b, c); }
    int joined(int first, Pair p) { return first * 100 + p.b * 10 + int(p.c.x); }
    compute {
        void main() {
            int v = o[0];
            o[1] = joined(v, pair(3, v, vec2(v++)));
            o[2] = joined(v, pair(v++, v, vec2(v++)));
        }
    }
}
"""
TARGETS = ["vulkan", "directx", "opengl", "wgsl", "slang", "metal"]


def _values(tmp_path, source, suffix, target, words):
    options = {}
    if target == "metal":
        path = tmp_path / f"program{suffix}"
        path.write_text(source)
        source = crosstl.translate(str(path), "metal", format_output=False)
        target, suffix = "vulkan", ".metal"
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    return list(
        kernel_values(
            tmp_path,
            source,
            target,
            [("i", words)],
            1,
            suffix=suffix,
            dx_layout=target == "directx",
            **options,
        )[0]
    )


@pytest.mark.parametrize("target", TARGETS)
def test_the_values_follow_the_text(tmp_path, target):
    # v is 1, then 2; 3 for last, 4 for b, a and c, then 5; 5 and 6 for b; 7.
    found = _values(tmp_path, CROSSGL, ".cgl", target, [1, 0, 0, 0, 0])
    assert found == [122, 4443, 5, 6, 14]


@pytest.mark.parametrize("target", TARGETS)
def test_rust_literals_too(tmp_path, target):
    assert _values(tmp_path, RUST, ".rs", target, [1, 0])[1] == 22


@pytest.mark.parametrize("target", TARGETS)
def test_a_nested_call_that_returns_a_structure(tmp_path, target):
    found = _values(tmp_path, CALLS, ".cgl", target, [1, 0, 0])
    assert found[1:] == [111, 233]


def test_values_without_side_effects_need_no_function(tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text(CROSSGL)
    code = crosstl.translate(str(path), "metal", format_output=False)
    assert "Pair_from_c_b_a(" in code
    assert "Pair_from_b_a_c(" in code
    # Three functions and four calls; the literal of twice(v) and v remains.
    assert code.count("_from_") == 3 + 4
    assert "from" not in crosstl.translate(str(path), "rust", format_output=False)
