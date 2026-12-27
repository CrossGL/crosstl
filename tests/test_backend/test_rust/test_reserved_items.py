"""Rust items whose names CrossGL reserves."""

import struct

import pytest

from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words

SOURCE = """
use spirv_std::spirv;
#[allow(non_upper_case_globals)]
const half: f32 = 2.0;
#[allow(non_upper_case_globals)]
pub static output: [f32; 3] = [0.5, 1.0, 4.0];
#[derive(Clone, Copy)]
#[repr(C)]
pub struct var { a: f32, b: i32 }
fn hull(x: f32) -> var { var { a: x * 2.0, b: 3 } }
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32],
) {
    let t = hull(a[0]);
    o[0] = t.a * half + output[2] * 32.0 + t.b as f32;
}
"""


def test_reserved_items_keep_their_values(tmp_path):
    words = computed_words(tmp_path, SOURCE, [1.5], 1)
    assert struct.unpack("<f", struct.pack("<I", *words)) == (6 + 128 + 3,)


@pytest.mark.parametrize(
    "target", ["opengl", "directx", "vulkan", "metal", "cuda", "hip", "wgsl", "rust"]
)
def test_reserved_items_translate(target):
    assert translate(SOURCE, target)


def test_methods_and_attributes_keep_their_names():
    text = parse_and_generate("""
        const half: f32 = 0.5;
        struct Unit { x: f32 }
        impl Unit { fn default() -> Unit { Unit { x: half } } }
        fn f() -> f32 { Unit::default().x }
        """)
    assert "Unit_default()" in text and "default_" not in text


def test_a_constant_with_an_attribute_is_kept():
    text = parse_and_generate("#[allow(dead_code)]\npub const SCALE: f32 = 2.0;")
    assert "SCALE = 2.0" in text
