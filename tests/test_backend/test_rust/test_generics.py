"""Generic Rust functions are imported as the instances their calls name."""

import pytest

import crosstl
from tests.test_backend.test_rust.test_codegen import parse_and_generate

HEADER = """
use spirv_std::glam::*;
use spirv_std::spirv;

fn twice<T: Copy + core::ops::Add<Output = T>>(x: T) -> T { x + x }
fn total<const N: usize>(x: [f32; N]) -> f32 {
    let mut s = 0.0;
    for i in 0..N { s += x[i]; }
    s
}
fn mix<'a, T>(a: &'a T, b: &'a T, t: f32) -> T
where T: Copy + core::ops::Mul<f32, Output = T> + core::ops::Add<Output = T> {
    *a * (1.0 - t) + *b * t
}
fn fourfold<T: Copy + core::ops::Add<Output = T>>(x: T) -> T { twice(twice(x)) }
fn unused<T>(x: T) -> T { x }

#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
"""


def shader(body):
    return HEADER + body + "\n}\n"


def flat(source):
    return " ".join(parse_and_generate(source).split())


def test_each_argument_type_has_one_instance():
    result = flat(
        shader(
            "o[0] = twice(o[1]) + twice(o[2]) + twice(3i32) as f32 + twice(4) as f32;"
        )
    )
    assert result.count("float twice_float(float x) { return (x + x); }") == 1
    assert result.count("int twice_int(int x) { return (x + x); }") == 1
    assert "twice_float(o[1])" in result and "twice_float(o[2])" in result
    assert "generic<" not in result


def test_vector_constants_give_the_type():
    result = flat(shader("o[0] = mix(&Vec3::ONE, &Vec3::Y, 0.5).x;"))
    assert "vec3 mix_vec3(vec3 a, vec3 b, float t)" in result


@pytest.mark.parametrize(
    "call", ["total([1.0, 2.0, 3.0])", "total::<3>([1.0, 2.0, 3.0])", "total(a)"]
)
def test_constant_parameters_come_from_the_array_or_the_call(call):
    result = flat(shader(f"let a = [o[1], 2.0, 3.0]; o[0] = {call};"))
    assert "float total_3(float x[3])" in result
    assert "i < 3" in result
    assert "= total_3(" in result


def test_an_instance_calls_instances():
    result = flat(shader("o[0] = fourfold(Vec2::splat(o[1])).y;"))
    assert "vec2 fourfold_vec2(vec2 x) { return twice_vec2(twice_vec2(x)); }" in result
    assert "vec2 twice_vec2(vec2 x)" in result


def test_an_uncalled_function_of_a_crate_with_an_entry_point_has_no_code():
    assert "unused" not in flat(shader("o[0] = 1.0;"))


def test_a_library_keeps_its_generic_functions():
    result = flat("pub fn same<'a, T: Copy, const N: usize>(x: [T; N]) -> T { x[0] }")
    assert "generic<T, N> T same(" in result


@pytest.mark.parametrize(
    "target",
    [
        "opengl",
        "directx",
        "vulkan",
        "metal",
        "wgsl",
        "slang",
        "rust",
        "cuda",
        "hip",
        "mojo",
    ],
)
def test_every_target_accepts_the_instances(tmp_path, target):
    path = tmp_path / "generics.rs"
    path.write_text(
        shader(
            "let a = [o[0], 1.0, 2.0];"
            "o[0] = total(a) + total::<2>([1.0, 2.0]) + twice(o[1]) + twice(3i32) as f32"
            " + mix(&Vec3::ONE, &Vec3::Y, 0.5).x;"
        )
    )
    assert crosstl.translate(str(path), backend=target)
