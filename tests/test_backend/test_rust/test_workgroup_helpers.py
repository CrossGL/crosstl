"""Workgroup memory that a rust-gpu entry point passes to helper functions stays the memory the workgroup shares."""

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_codegen import parse_and_generate
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words

BARRIER = "unsafe { spirv_std::arch::workgroup_memory_barrier_with_group_sync(); }"
ROTATE = f"""
fn fill(cells: &mut [u32; 4], i: usize, v: u32) {{ cells[i] = v; }}
fn rotate(tile: &mut [u32; 4], total: &mut u32, i: usize, v: u32) -> u32 {{
    fill(tile, i, v);
    {BARRIER}
    let mut sum = 0;
    for x in tile.iter() {{ sum += *x; }}
    if i == 0 {{ *total = sum; }}
    {BARRIER}
    tile[(i + 1) % tile.len()] + *total * 100
}}
"""
MEMORY = "#[spirv(workgroup)] tile: &mut [u32; 4], #[spirv(workgroup)] sum: &mut u32,"


def kernel(items, parameters, body):
    return f"""
use spirv_std::spirv;
{items}
#[spirv(compute(threads(4)))]
pub fn main_cs(
    #[spirv(local_invocation_index)] i: u32,
    {parameters}
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] given: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [u32],
) {{
    {body}
}}
"""


ROTATED = kernel(
    ROTATE,
    MEMORY,
    "let i = i as usize; o[i] = rotate(tile, &mut *sum, i, given[i] as u32);",
)


def test_helpers_see_the_writes_of_the_other_invocations(tmp_path):
    words = computed_words(tmp_path, ROTATED, [3.0, 5.0, 7.0, 11.0], 4)
    assert words == (2605, 2607, 2611, 2603)


def test_a_helper_names_the_memory_instead_of_copying_it():
    output = parse_and_generate(ROTATED)
    assert "groupshared uint tile_memory[4];" in output
    assert "groupshared uint sum_memory;" in output
    assert "void fill_tile_memory(uint i, uint v)" in output
    assert "inout" not in output


@pytest.mark.parametrize(
    "target",
    "vulkan directx metal opengl wgsl slang cuda hip opencl rust mojo".split(),
)
def test_every_target_takes_the_helpers(target):
    assert "tile_memory" in translate(ROTATED, target).lower()


def test_each_variable_gets_its_own_copy_of_the_helper():
    output = parse_and_generate(
        kernel(
            "fn put(cells: &mut [u32; 4], i: usize) { cells[i] = 1; }",
            "#[spirv(workgroup)] a: &mut [u32; 4], #[spirv(workgroup)] b: &mut [u32; 4],",
            "put(a, i as usize); put(b, i as usize); let mut own = [0u32; 4]; put(&mut own, 1); o[0] = own[1];",
        )
    )
    assert "put_a_memory(uint i)" in output
    assert "put_b_memory(uint i)" in output
    assert "void put(inout uint cells[4], uint i)" in output


@pytest.mark.parametrize(
    "helper",
    [
        "fn put<const N: usize>(cells: &mut [u32; N], i: usize) { cells[i] = 1; }",
        "fn put(cells: &mut [u32; 4], i: usize) { let cells = [1u32; 4]; }",
    ],
    ids=["generic", "hidden"],
)
def test_a_helper_that_cannot_name_the_memory_is_refused(helper):
    with pytest.raises(RustImportRefused, match="workgroup memory 'tile' passed"):
        parse_and_generate(kernel(helper, MEMORY, "put(tile, i as usize);"))
