"""Metal arguments for blocks without a binding, beside entry parameters that name theirs."""

import re

import crosstl

SOURCE = """#![no_std]
use spirv_std::{spirv, glam::UVec3};
#[derive(Copy, Clone)]
#[repr(C)]
pub struct Push { pub width: u32, pub seed: u32 }
#[spirv(compute(threads(8)))]
pub fn main_cs(#[spirv(global_invocation_id)] id: UVec3, #[spirv(push_constant)] pc: &Push,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &mut [f32]) {
    b[id.x as usize] = a[id.y as usize] + pc.seed as f32;
}
"""


def test_a_push_constant_takes_a_free_buffer_index(tmp_path):
    path = tmp_path / "kernel.rs"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    bound = dict(re.findall(r"[*&]\s*(\w+) \[\[buffer\((\d)\)\]\]", code))
    assert bound == {"a": "0", "b": "1", "pc": "2"}
