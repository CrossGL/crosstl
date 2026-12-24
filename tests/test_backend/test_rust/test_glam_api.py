"""Rust input writes glam's matrix and vector methods, and num_traits' float functions, as CrossGL operations.

Each case imports a rust-gpu kernel to CrossGL, checks the CrossGL that computes what glam's or num_traits' source
computes, and writes the CrossGL back to Rust, which is compiled with rust-gpu when a build is configured
(``CROSSTL_COVERAGE_RUST_GPU``).
"""

from __future__ import annotations

import pytest

from crosstl.backend.import_refusals import RustImportRefused
from tests.test_backend.test_rust.test_rust_input_exact_semantics import float_kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import (
    round_trip,
    translate,
)


def test_matrix_constructors_read_columns(tmp_path):
    source = float_kernel("""    let a = fin[i];
    let m = Mat4::from_cols(Vec4::splat(a), Vec4::new(0.0, a, 0.0, 0.0), Vec4::Z, Vec4::W);
    let n = Mat3::from_mat4(m);
    let d = Mat2::from_diagonal(Vec2::new(a, 2.0));
    let c = Mat2::from_cols_array(&[a, 1.0, 2.0, 3.0]);
    let e: [f32; 4] = [a, 0.5, 0.25, 4.0];
    let f = Mat2::from_cols_array(&e);
    outp[i] = m.w_axis.w + n.z_axis.z + d.y_axis.y + c.x_axis.y + f.y_axis.x;""")
    crossgl, rust = round_trip(source, tmp_path)
    assert (
        "mat4(vec4(a), vec4(0.0, a, 0.0, 0.0), vec4(0.0, 0.0, 1.0, 0.0), vec4(0.0, 0.0, 0.0, 1.0))"
        in crossgl
    )
    assert "mat3 n = mat3(m);" in crossgl
    assert "mat2(vec2(a, 2.0).x, 0.0, 0.0, vec2(a, 2.0).y)" in crossgl
    assert "mat2 c = mat2(a, 1.0, 2.0, 3.0);" in crossgl
    assert "mat2(e[0], e[1], e[2], e[3])" in crossgl
    assert "m[3].w" in crossgl and "f[1].x" in crossgl
    assert "from_cols" not in crossgl and "_axis" not in crossgl
    assert "fn probe" in rust


def test_matrix_methods_are_crossgl_operators_and_functions(tmp_path):
    source = float_kernel(
        """    let a = fin[i];
    let m = Mat4::from_cols(Vec4::splat(a), Vec4::Y, Vec4::Z, Vec4::W);
    let n = Mat3::from_mat4(m);
    let p = m.transform_point3(Vec3::splat(a));
    let q = m.transform_vector3(Vec3::splat(a));
    let r = m.row(1);
    let s = m.mul_vec4(m.x_axis) + m.col(2);
    let t = n.mul_transpose_vec3(Vec3::X);
    let u = n.mul_mat3(n).add_mat3(n).mul_scalar(2.0).div_scalar(a);
    outp[i] = p.x + q.y + r.z + s.w + t.x + u.y_axis.z + n.determinant() + n.inverse().x_axis.y + n.transpose().y_axis.x;"""
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "(m * vec4(vec3(a), 1.0)).xyz" in crossgl
    assert "(mat3(m) * vec3(a))" in crossgl
    assert "transpose(m)[1]" in crossgl
    assert "((m * m[0]) + m[2])" in crossgl
    # transpose(n) * v is v * n.
    assert "(vec3(1.0, 0.0, 0.0) * n)" in crossgl
    assert "((((n * n) + n) * 2.0) / a)" in crossgl
    assert "determinant(n)" in crossgl and "inverse(n)[0].y" in crossgl
    assert "transpose(n)[1].x" in crossgl


def test_vector_comparisons_and_bool_vector_reductions(tmp_path):
    source = float_kernel(
        """    let v = Vec3::new(fin[i], fin[i + 1], fin[i + 2]);
    let b = v.cmplt(Vec3::ONE);
    let k = v.cmpge(Vec3::ZERO);
    let bits = b.bitmask() as f32;
    outp[i] = if b.all() && k.any() { 1.0 } else { 0.0 } + bits + if b.test(1) { 1.0 } else { 0.0 };"""
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "lessThan(v, vec3(1.0, 1.0, 1.0))" in crossgl
    assert "greaterThanEqual(v, vec3(0.0, 0.0, 0.0))" in crossgl
    assert "(all(b) && any(k))" in crossgl
    assert "((uint(b.x) << 0u) | (uint(b.y) << 1u) | (uint(b.z) << 2u))" in crossgl
    assert "b[1]" in crossgl


def test_wrapping_operators_and_conversions(tmp_path):
    source = float_kernel(
        """    let u = UVec3::new(1, 2, 3).wrapping_add(UVec3::splat(iin[i] as u32));
    let w = IVec3::splat(iin[i]).wrapping_sub_unsigned(UVec3::ONE);
    let x = IVec3::splat(iin[i]).wrapping_mul(IVec3::splat(3));
    outp[i] = u.as_vec3().x + w.as_vec3().y + x.as_vec3().z;"""
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "(uvec3(1, 2, 3) + uvec3(uint(iin[i])))" in crossgl
    # The unsigned operand converts by its bits, as glam's `rhs as i32` does.
    assert "(ivec3(iin[i]) - ivec3(uvec3(1, 1, 1)))" in crossgl
    assert "(ivec3(iin[i]) * ivec3(3))" in crossgl
    assert "vec3(u).x" in crossgl and "vec3(w).y" in crossgl
    assert "wrapping" not in crossgl and "as_vec3" not in crossgl


def test_num_traits_float_functions(tmp_path):
    source = float_kernel(
        """    let a = fin[i];
    let b = fin[i + 1];
    let s = if a.is_sign_negative() { 1.0 } else { 0.0 };
    outp[i] = a.log(b) + a.copysign(b) + f32::nan() + f32::epsilon() + s + a.acosh() + b.asinh() + a.atanh();"""
    )
    crossgl, _ = round_trip(source, tmp_path)
    assert "(log(a) / log(b))" in crossgl
    assert (
        "uintBitsToFloat((floatBitsToUint(a) & 0x7fffffffu) | (floatBitsToUint(b) & 0x80000000u))"
        in crossgl
    )
    assert "uintBitsToFloat(0x7fc00000u)" in crossgl
    assert "1.1920929e-7" in crossgl
    assert "((floatBitsToUint(a) & 0x80000000u) != 0u)" in crossgl
    assert "acosh(a)" in crossgl and "asinh(b)" in crossgl and "atanh(a)" in crossgl


@pytest.mark.parametrize(
    "body, construct",
    [
        (
            "    let m = Mat2::from_cols_array(&[fin[i], 1.0, 2.0]);\n    outp[i] = m.x_axis.x;",
            "from_cols_array",
        ),
        (
            "    let m = Mat2::from_diagonal(Vec2::splat(next(i)));\n    outp[i] = m.x_axis.x;",
            "from_diagonal",
        ),
    ],
)
def test_lowerings_that_cannot_keep_glam_semantics_are_refused(body, construct):
    items = "\nfn next(i: usize) -> f32 {\n    i as f32\n}\n" if "next(" in body else ""
    with pytest.raises(RustImportRefused, match=construct):
        translate(float_kernel(body, items), "cgl")
