"""Rust unions read as CrossGL structures with overlapping members."""

import struct

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words

SOURCE = """
use spirv_std::spirv;
#[derive(Clone, Copy)]
#[repr(C)]
union Bits { f: f32, u: u32 }
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [f32],
) {
    let mut b = Bits { f: a[0] };
    unsafe { b.u = (b.u >> 16) | 0x3F80_0000; o[0] = b.f; }
    let c = Bits { u: 0x4000_0000 };
    o[1] = unsafe { c.f };
}
"""


def test_fields_share_their_bytes(tmp_path):
    value = 3.25
    words = computed_words(tmp_path, SOURCE, [value], 2)
    (bits,) = struct.unpack("<I", struct.pack("<f", value))
    assert words == ((bits >> 16) | 0x3F800000, 0x40000000)


@pytest.mark.parametrize(
    "target", ["opengl", "directx", "vulkan", "metal", "cuda", "hip", "wgsl", "rust"]
)
def test_unions_translate(target):
    assert translate(SOURCE, target)


def test_union_stays_an_ordinary_name():
    text = parse_and_generate("fn f(union: f32) -> f32 { let x = union; x }")
    assert "union" in text and "union_layout" not in text


def test_a_field_without_a_known_layout_is_refused():
    source = SOURCE.replace("u: u32 }", "u: u32, s: Sampler }")
    with pytest.raises(RustImportRefused, match="union 'Bits'"):
        translate(source, "opengl")
