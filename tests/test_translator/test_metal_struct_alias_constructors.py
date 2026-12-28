"""Metal aggregate initialization through an alias of a concrete structure."""

import pytest

import crosstl
from crosstl.translator.refusals import MetalRefusal, TargetRefusal
from tests.metal_compute_dispatch import dispatch_word_buffer

RUST = """#![no_std]
use spirv_std::spirv;

#[derive(Clone, Copy)]
struct Pair {
    first: u32,
    second: u32,
}

type Couple = Pair;
type Duo = Couple;

#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] data: &mut [u32]) {
    let c = Duo { second: data[1], first: data[0] };
    data[2] = c.first * 100 + c.second;
}
"""


def _metal(tmp_path, source, suffix="rs"):
    path = tmp_path / f"alias.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


def test_metal_rust_alias_resolves_the_concrete_fields_in_declaration_order(tmp_path):
    code = _metal(tmp_path, RUST)
    assert "Pair c = Pair{data[0], data[1]};" in code
    assert "Duo" not in code and "Couple" not in code
    assert "c.first" in code and "c.second" in code


def test_metal_dispatches_the_alias_constructor(tmp_path):
    code = _metal(tmp_path, RUST)
    assert dispatch_word_buffer(
        code, tmp_path, [6, 41, -1, 7], "CROSSTL_REQUIRE_METAL_ALIAS_CONSTRUCTOR"
    ) == [6, 41, 641, 7]


@pytest.mark.parametrize(
    "fields,reason",
    [
        ("second: data[1], absent: data[0]", "has no field absent"),
        ("first: data[0]", "missing fields: second"),
    ],
)
def test_a_metal_alias_must_supply_the_declared_fields(tmp_path, fields, reason):
    source = RUST.replace("second: data[1], first: data[0]", fields)
    with pytest.raises(TargetRefusal, match=reason):
        _metal(tmp_path, source)


def test_an_alias_cannot_reorder_effectful_fields(tmp_path):
    source = """shader main {
        typedef Pair Alias;
        struct Pair { int a; int b; };
        int bump(inout int x) { x += 1; return x; }
        compute {
            void main() {
                int v = 1;
                let p = Alias { b: bump(v), a: v };
            }
        }
    }"""
    with pytest.raises(MetalRefusal, match="reorder effectful fields"):
        _metal(tmp_path, source, "cgl")
