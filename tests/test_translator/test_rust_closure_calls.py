"""Local closures, ``let`` patterns that hide other variables and the image types of ``spirv_std`` in Rust shaders."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CLOSURES = """use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] v: &[f32], #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] out: &mut [f32]) {
    let k = v[0];
    let g = |x: f32| x * k + 1.0;
    let pick = |x: f32, (a, b): (f32, f32)| -> f32 { if x > 1.0 { return a; } b };
    let mut total = 0.0f32;
    let mut add = |d: f32| total += d;
    add(1.0); add(k);
    out[0] = g(v[1]) * (g(2.0) + 1.0);
    out[1] = pick(k, (3.0, 4.0)) + pick(0.5, (3.0, v[1]));
    out[2] = total;
    let x = 5.0; let swap = |x: f32, y: f32| x - y;
    out[3] = swap(v[1], x);
    let both = |i: usize| { let s = g(v[i]); s + g(s) };
    let mut i = 0usize;
    while g(i as f32) < 8.0 { i += 1; }
    out[4] = both(1); out[5] = i as f32;
}
"""
PATTERNS = """use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32]) {
    let (a, b) = (1.0f32, 2.0f32);
    let (a, b) = (b * 3.0, a);
    { let (a, c) = (b, a); out[0] = a + c; }
    out[1] = a * b;
}
"""
MOVED = """
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] out: &mut [f32]) {
    let k = 2.0f32;
    let twice = |x: f32| x * k;
    { let k = 7.0f32; out[1] = k; }
    let square = |v: f32| -> f32 { let w = v; w * w };
    let both = |v: f32| twice(square(v));
    out[0] = both(3.0);
}
"""
IMAGE = """
use spirv_std::{spirv, Sampler, image::Image2d, glam::*};
#[spirv(fragment)]
pub fn main_fs(uv: Vec2, #[spirv(descriptor_set = 0, binding = 0)] tex: &Image2d,
               #[spirv(descriptor_set = 0, binding = 1)] smp: &Sampler, output: &mut Vec4) {
    let texel: Vec4 = tex.sample(*smp, uv);
    *output = texel;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_closures_compute_at_their_calls(tmp_path, target):
    buffers = [("f", [2.0, 3.0]), ("f", [0.0] * 6)]
    result = kernel_values(tmp_path, CLOSURES, target, buffers, 1, ".rs")
    # g(x) = 2 x + 1
    assert result[1] == [42.0, 6.0, 3.0, -2.0, 22.0, 4.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_pattern_hides_variables_after_its_statement(tmp_path, target):
    result = kernel_values(tmp_path, PATTERNS, target, [("f", [0.0] * 2)], 1, ".rs")
    assert result[0] == [7.0, 6.0]


def _translated(tmp_path, source, target):
    path = tmp_path / "s.rs"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("metal", "opencl", "cuda", "hip", "mojo"))
def test_the_other_targets_have_no_closures(tmp_path, target):
    assert "lambda" not in _translated(tmp_path, CLOSURES, target)


def test_closures_call_closures(tmp_path):
    code = _translated(
        tmp_path, MOVED.replace("{ let k = 7.0f32; out[1] = k; }", ""), "cgl"
    )
    assert "lambda" not in code


def test_a_closure_whose_variable_is_declared_twice_is_refused(tmp_path):
    with pytest.raises(Exception, match="twice|lambda"):
        _translated(tmp_path, MOVED, "vulkan")


@pytest.mark.parametrize(
    "target", ("metal", "directx", "vulkan", "opengl", "wgsl", "slang", "rust")
)
def test_the_image_types_of_spirv_std_have_a_meaning(tmp_path, target):
    assert "Image2d;" not in _translated(tmp_path, IMAGE, target)
