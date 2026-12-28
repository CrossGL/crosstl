"""A typed, single-output rust-gpu image operation can be expressed in CrossGL."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)

_HEADER = """#![no_std]
#![feature(asm_experimental_arch)]
use core::arch::asm;
use spirv_std::glam::*;
use spirv_std::{spirv, Image, Sampler};

#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] values: &mut [Vec4],
"""

_FETCH = _HEADER + """
    #[spirv(descriptor_set = 0, binding = 2)] table: &Image!(buffer, type=f32, sampled),
) {
    let index = (id.x as i32) & 3;
    let mut value = Vec4::ZERO;
    unsafe {
        asm!(
            "%i = OpLoad _ {pos}",
            "%t = OpLoad _ {resource}",
            "%pixel = OpImageFetch typeof*{dst} %t %i",
            "OpStore {dst} %pixel",
            dst = in(reg) &mut value,
            resource = in(reg) table,
            pos = in(reg) &index,
        );
    }
    values[id.x as usize] = value;
}
"""

_SAMPLE = _HEADER + """
    #[spirv(descriptor_set = 0, binding = 2)] strip: &Image!(1D, type=f32, sampled, arrayed),
    #[spirv(descriptor_set = 0, binding = 3)] sampler: &Sampler,
) {
    let uv = Vec2::new(id.x as f32, 1.0);
    let level = 1.0f32;
    let mut value = Vec4::ZERO;
    unsafe {
        asm!(
            "%x = OpLoad _ {state}",
            "%y = OpLoad _ {resource}",
            "%s = OpSampledImage _ %y %x",
            "%m = OpLoad _ {level}",
            "%p = OpLoad _ {pos}",
            "%pixel = OpImageSampleExplicitLod typeof*{dst} %s %p Lod %m",
            "OpStore {dst} %pixel",
            dst = in(reg) &mut value,
            pos = in(reg) &uv,
            level = in(reg) &level,
            state = in(reg) sampler,
            resource = in(reg) strip,
        );
    }
    values[id.x as usize] = value;
}
"""


@pytest.mark.parametrize(
    "source,expression,instruction",
    [
        (_FETCH, "texelFetch(table, index)", "OpImageFetch"),
        (_SAMPLE, "textureLod(strip, sampler_, uv, level)", "OpImageSampleExplicitLod"),
    ],
)
def test_typed_read_round_trip_keeps_named_operands(
    source, expression, instruction, tmp_path
):
    crossgl, rust = round_trip(source, tmp_path)
    assert f"value = {expression};" in crossgl
    assert rust.count(instruction) == 1


@pytest.mark.parametrize(
    "source",
    [
        _FETCH.replace("%t %i", "%i %t"),
        _FETCH.replace("%t %i", "%t %missing"),
        _FETCH.replace("%t %i", "%t %i Lod %i"),
        _FETCH.replace("typeof*{dst}", "typeof*{pos}"),
        _FETCH.replace("OpStore {dst}", "OpStore {pos}"),
        _FETCH.replace("OpStore {dst} %pixel", "OpStore {dst} %i"),
        _FETCH.replace("OpImageFetch", "OpImageRead"),
        _FETCH.replace("&mut value", "&value"),
        _FETCH.replace("&index", "&(index + 1)"),
        _FETCH.replace(
            "pos = in(reg) &index,", "pos = in(reg) &index, options(nomem),"
        ),
        _FETCH.replace('"%t = OpLoad', '"OpKill", "%t = OpLoad'),
        _FETCH.replace('"%t = OpLoad', '"%i = OpLoad _ {pos}", "%t = OpLoad'),
        _FETCH.replace("OpLoad _ {resource}", "OpLoad _ {resource} Volatile"),
        _FETCH.replace("asm!(", "other::asm!("),
        _SAMPLE.replace("Lod %m", "Bias %m"),
        _SAMPLE.replace("%s %p Lod", "%y %p Lod"),
        _SAMPLE.replace("1.0f32", "1u32"),
        _SAMPLE.replace("%y %x", "%x %y"),
    ],
)
def test_other_assembly_and_incomplete_data_flow_stay_refused(source):
    with pytest.raises(RustImportRefused, match="inline assembly"):
        translate(source, "cgl")
