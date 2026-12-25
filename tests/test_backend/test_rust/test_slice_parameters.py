"""Functions that take a slice get the type of the array or the storage buffer each call passes."""

from __future__ import annotations

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

SLICES = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

fn total(v: &[f32]) -> f32 {
    let mut sum = 0.0;
    for i in 0..v.len() {
        sum += v[i];
    }
    sum
}

fn fill(v: &mut [f32], x: f32) {
    v[0] = x;
    v[1] = x + 1.0;
}

fn fill_twice(v: &mut [f32], x: f32) {
    fill(v, x);
    v[1] *= 2.0;
}

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &[f32],
) {
    let mut a = [1.0f32, 2.0, 4.0];
    let c = [8.0f32, 16.0];
    fill_twice(&mut a, b[0]);
    fill(o, b[1]);
    o[2] = total(&a) + total(&c) * 100.0;
    o[3] = total(b);
}
"""
TARGETS = [
    "directx",
    "opengl",
    "vulkan",
    "wgsl",
    "slang",
    "cuda",
    "hip",
    "opencl",
    "rust",
    "mojo",
]


def _translate(tmp_path, target, source=SLICES):
    path = tmp_path / "kernel.rs"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
def test_a_slice_parameter_is_an_array_or_a_buffer(tmp_path, target):
    code = _translate(tmp_path, target)
    language = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}.get(
        target, target
    )
    if not validators.missing(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl", "wgsl"])
def test_the_values_reach_the_caller(tmp_path, target):
    output, _ = kernel_values(
        tmp_path,
        SLICES,
        target,
        [("f", [0.0] * 4), ("f", [3.0, 5.0, 7.0])],
        1,
        suffix=".rs",
    )
    # a is {3, 8, 4} after both functions wrote it, and b holds three elements.
    assert list(output) == [5.0, 6.0, 15.0 + 2400.0, 15.0]


def test_the_length_of_a_buffer_follows_it_into_the_function(tmp_path):
    code = _translate(tmp_path, "opencl")
    assert "__global const float* b, uint b_length)" in code
    assert "(__global float* v, uint v_length)" in code
    assert "b_length: UInt32" in _translate(tmp_path, "mojo")


def test_a_slice_of_unknown_origin_is_refused(tmp_path):
    source = SLICES.replace("total(&c)", "total(&c[0..1])")
    with pytest.raises(Exception) as caught:
        _translate(tmp_path, "hip", source)
    assert "project.translate" in str(getattr(caught.value, "code", caught.value))
