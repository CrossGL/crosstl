"""Rust's checked reads of slices compare the index with the length, and closures work on array literals."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

LOOKUPS = """
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] d: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [u32],
) {
    if let Some(&x) = d.get(id.x as usize) {
        o[0] = x;
    }
    let y = d.get(1).copied().unwrap_or(7);
    if let Some(v) = o.get_mut(3) {
        *v = y;
    }
    let t = [1u32, 2, 3];
    o[2] = *t.get(id.y as usize).unwrap_or(&9);
    if let Some(l) = d.last() {
        o[1] = *l;
    }
    if d.is_empty() {
        return;
    }
    o[4] = match d.get(2) {
        Some(z) => *z,
        None => 0,
    };
}
"""
LOOPS = """
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] d: &[u32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] o: &mut [u32],
) {
    let mut i = 0usize;
    let mut sum = 0u32;
    while let Some(&x) = d.get(i) {
        sum += x;
        i += 1;
    }
    o[0] = sum;
    o[1] = d.get(i).is_none() as u32;
    o[2] = d.first().copied().unwrap() + d.last().unwrap();
    let before = d[0] as usize - 1;
    let back = before.wrapping_sub(5);
    o[3] = if let Some(x) = d.get(back)
        && *x > 0
    {
        1
    } else {
        2
    };
    if let Some(slot) = o.get_mut(4) {
        *slot += 10;
        *slot *= 2;
    }
}
"""
LITERALS = """
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let k = o[0];
    let g = [k + 1.0, 3.0].map(|x| x * x + 1.0).iter().product::<f32>();
    let h: f32 = [k, 2.0, 5.0].iter().sum();
    let m = [k, 7.0].iter().copied().fold(0.0f32, f32::max);
    o[0] = g + h + m;
}
"""
CASES = {
    "lookups": (LOOKUPS, [("I", [5, 6]), ("I", [1] * 5)], [5, 6, 1, 6, 0]),
    "loops": (LOOPS, [("I", [1, 6, 9]), ("I", [0, 0, 0, 0, 3])], [16, 1, 10, 2, 26]),
    "literals": (LITERALS, [("f", [2.0])], [116.0]),
}


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", CASES)
def test_values(tmp_path, name, target):
    source, buffers, expected = CASES[name]
    values = kernel_values(tmp_path, source, target, buffers, 1, suffix=".rs")
    assert values[-1] == expected


@pytest.mark.parametrize("target", ("metal", "cuda", "hip", "opencl", "mojo"))
@pytest.mark.parametrize("name", CASES)
def test_other_targets_compile(tmp_path, name, target):
    if validators.missing(target):
        pytest.skip(f"no compiler for {target}")
    path = tmp_path / "lookups.rs"
    path.write_text(CASES[name][0], encoding="utf-8")
    written = crosstl.translate(str(path), backend=target, format_output=False)
    result = validators.validate(target, written, "compute")
    assert result.accepted, result.log


def test_a_method_of_the_program_named_get_stays_its_own(tmp_path):
    path = tmp_path / "own.rs"
    path.write_text(
        "struct Table { v: [f32; 4] }\n"
        "impl Table { fn get(&self, i: usize) -> f32 { self.v[i] * 2.0 } }\n"
        "fn f(t: &Table) -> f32 { t.get(1) }\n",
        encoding="utf-8",
    )
    written = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "Table_get(t, 1)" in written
