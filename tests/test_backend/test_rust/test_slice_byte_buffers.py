"""``ByteAddressableBuffer::from_slice(words)`` reads and writes the words of the slice."""

import struct

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words


def kernel(body, items=""):
    return f"""
use spirv_std::glam::*;
use spirv_std::spirv;
use spirv_std::ByteAddressableBuffer;
{items}
#[spirv(compute(threads(1)))]
pub fn main_cs(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] words: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [u32],
) {{
    {body}
}}
"""


COPY = kernel("""
    let given = ByteAddressableBuffer::from_slice(words);
    let mut out = ByteAddressableBuffer::from_mut_slice(o);
    unsafe {
        let pair: Vec2 = given.load(4);
        let scale = given.load::<f32>(0);
        let count: i32 = given.load_unchecked(id.x * 4 + 12);
        out.store(0, pair * scale);
        out.store(8, UVec3::new(7, 8, 9));
        out.store(20, count - 3);
        let back: u32 = out.as_ref().load(8);
        out.store_unchecked(24, back + 1);
    }
""")


def test_values_are_loaded_and_stored_at_byte_offsets(tmp_path):
    whole = struct.unpack("<f", struct.pack("<i", 1))[0]
    words = computed_words(tmp_path, COPY, [2.0, 1.5, -4.0, whole], 7)
    pair = struct.unpack("<2I", struct.pack("<2f", 3.0, -8.0))
    assert words == (*pair, 7, 8, 9, 2**32 - 2, 8)


@pytest.mark.parametrize(
    "target", "vulkan directx metal opengl wgsl slang cuda hip opencl rust".split()
)
def test_every_target_takes_the_words(target):
    assert "ByteAddressableBuffer" not in translate(COPY, target)


@pytest.mark.parametrize(
    "body, items, reason",
    [
        (
            "let p: Pair = unsafe { ByteAddressableBuffer::from_slice(words).load(0) }; o[0] = p.b;",
            "#[derive(Clone, Copy)] pub struct Pair { a: u32, b: u32 }",
            "load of Pair",
        ),
        (
            "let v: UVec2 = unsafe { ByteAddressableBuffer::from_slice(words).load(at(o)) }; o[0] = v.x;",
            "fn at(o: &mut [u32]) -> u32 { o[1] += 4; o[1] }",
            "an operand that calls a function",
        ),
    ],
    ids=["structure", "call"],
)
def test_what_has_no_words_is_refused(body, items, reason):
    with pytest.raises(RustImportRefused, match=reason):
        parse_and_generate(kernel(body, items))
