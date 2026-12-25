"""Rust tuples are imported as structures, with the types their context or their elements name."""

import pytest

import crosstl
from tests.test_backend.test_rust.test_codegen import parse_and_generate

TARGETS = [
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
]
SHADER = """
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;

struct Holder { pair: (f32, Vec2), scale: f32 }
fn split(x: f32) -> (f32, i32) { (x.fract(), x as i32) }
fn both(p: (f32, Vec2)) -> f32 { p.0 + p.1.x }
fn nested(x: f32) -> ((f32, f32), Vec2) { let q = (x, 2.0); (q, Vec2::ONE) }
fn pick(c: bool) -> (u32, f32) { if c { (1, 2.0) } else { return (3, 4.0); } }

#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let t = split(o[0]);
    let (a, b) = split(o[1]);
    let mut m = (1.0f32, 2u32);
    m.0 += 1.0;
    m = (3.0, 4);
    let n = nested(o[3]);
    let ((e, _), g) = n;
    let arr = [(1.0f32, 2.0f32), (3.0, 4.0)];
    let mut total = 0.0;
    for (i, v) in arr.iter().enumerate() { total += v.0 * i as f32; }
    for (i, (x, y)) in arr.iter().enumerate() { total += x * y * i as f32; }
    let h = Holder { pair: (1.0, Vec2::ONE), scale: 2.0 };
    o[0] = t.0 + t.1 as f32 + a + b as f32 + m.0 + m.1 as f32 + both((1.0, Vec2::ONE));
    o[1] = n.0.1 + e + g.y + arr[1].1 + total + h.pair.1.y * h.scale + pick(o[4] > 0.0).1;
}
"""
GLAM = """
use spirv_std::glam::*;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32]) {
    let v = Vec3::new(o[0], o[1], o[2]);
    let q = Quat::from_xyzw(o[3], o[4], o[5], o[6]);
    let (s, c) = o[0].sin_cos();
    let (axis, angle) = q.to_axis_angle();
    let (n, size) = v.normalize_and_length();
    let (scale, rotation, offset) = Mat4::from_quat(q).to_scale_rotation_translation();
    let (x, y, z) = q.to_euler(EulerRot::XYZ);
    let w = rotation * offset + scale;
    o[0] = s + c + axis.x + angle + n.x + size + v.sin_cos().1.z + n.any_orthonormal_pair().0.x;
    o[1] = x + y + z + w.x + Mat3::from_quat(q).to_euler(EulerRot::YXYEx).2;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source", [SHADER, GLAM], ids=["values", "glam"])
def test_tuples_translate(tmp_path, source, target):
    path = tmp_path / "tuples.rs"
    path.write_text(source)
    assert crosstl.translate(str(path), backend=target)


def flat(code):
    return " ".join(parse_and_generate(code).split())


def test_a_tuple_type_is_one_structure():
    result = flat(SHADER)
    assert result.count("struct Tuple_float_int { float field0; int field1; }") == 1
    assert "Tuple_float_int split(float x)" in result
    assert result.index("struct Tuple_float_vec2 {") < result.index("struct Holder {")
    assert "Tuple<" not in result


def test_a_tuple_takes_the_types_of_its_context():
    result = flat(SHADER)
    assert "m = Tuple_float_uint(3.0, 4);" in result
    assert "Tuple_Tuple_float_float_vec2(q, vec2(1.0, 1.0))" in result
    assert "return Tuple_uint_float(1, 2.0);" in result
    assert "return Tuple_uint_float(3, 4.0);" in result


def test_nested_patterns_and_fields_read_the_members():
    result = flat(SHADER)
    assert "float e = _rust_match_tuple_1.field0.field0;" in result
    assert "vec2 g = _rust_match_tuple_1.field1;" in result
    assert "n.field0.field1" in result
    assert "float x = arr[i].field0; float y = arr[i].field1;" in result


def test_a_destructuring_assignment_reads_every_value_first():
    result = flat("""
        fn swap(x: f32, y: f32) -> (f32, f32) { (y, x) }
        fn f(x: f32, y: f32) -> f32 {
            let (mut a, mut b) = (x, y);
            (a, b) = (b, a);
            (a, _) = swap(a, b);
            a - b
        }
    """)
    assert "float a = x; float b = y;" in result
    assert (
        "float _rust_match_tuple_0; _rust_match_tuple_0 = b; float _rust_match_tuple_1; "
        "_rust_match_tuple_1 = a; a = _rust_match_tuple_0; b = _rust_match_tuple_1;"
    ) in result
    assert "_rust_match_tuple_2 = swap(a, b); a = _rust_match_tuple_2.field0;" in result


def test_a_comparison_with_a_tuple_compares_the_members():
    result = flat("""
        fn f(p: (f32, i32), a: i32) -> bool { p == (1.0, a) && (a, 2) != (3, a) }
    """)
    assert "((p.field0 == 1.0) && (p.field1 == a))" in result
    assert "((a != 3) || (2 != a))" in result


def test_euler_orders_of_equal_axes_are_glams():
    result = flat(GLAM)
    assert "Tuple_float_float_float glam_mat3_to_euler_yxyex(mat3 m)" in result
    assert "glam_quat_to_euler_xyz(q)" in result


def test_a_tuple_of_types_without_a_counterpart_stays_a_tuple():
    assert "Tuple<str, uint>" in parse_and_generate(
        "fn f(names: (&str, u32)) -> u32 { 1 }"
    )
