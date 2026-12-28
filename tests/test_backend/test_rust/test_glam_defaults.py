"""glam defaults preserve identity for matrices and rotations and zero for other vectors."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tests.test_backend.test_rust.test_rust_input_round_trip import translate


@pytest.mark.parametrize(
    "kind",
    ("Mat2", "Mat3", "Mat3A", "Mat4", "DMat2", "DMat3", "DMat4", "Quat", "DQuat"),
)
def test_glam_default_matches_explicit_identity(kind):
    source = f"use spirv_std::glam::*; fn value() -> {kind} {{ {kind}::default() }}"
    assert translate(source, "cgl") == translate(
        source.replace("default()", "IDENTITY"), "cgl"
    )


def test_derive_default_preserves_original_field_types():
    source = """
use spirv_std::glam::*;
type Rotation = Quat;
#[derive(Default)]
struct Pose {
    translation: Vec4,
    rotations: [Rotation; 2],
    stretch: Mat2,
}
fn value() -> Pose { Pose::default() }
"""
    rotation = "vec4(0.0, 0.0, 0.0, 1.0)"
    assert (
        "return Pose(vec4(0.0, 0.0, 0.0, 0.0), "
        f"{{{rotation}, {rotation}}}, mat2(1.0, 0.0, 0.0, 1.0));"
    ) in translate(source, "cgl")


def test_local_quat_struct_keeps_its_own_default():
    source = """
#[derive(Default)]
struct Quat { value: f32 }
fn value() -> Quat { Quat::default() }
"""
    assert "return Quat(0.0);" in translate(source, "cgl")


def test_absent_matrix_payload_stays_zero():
    source = "use spirv_std::glam::*; fn value() -> Option<Mat2> { None }"
    assert "Option_mat2(false, mat2(0.0, 0.0, 0.0, 0.0))" in translate(source, "cgl")


_KERNEL = """
#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;

#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] outp: &mut [Vec4],
) {
    let m = Mat4::default();
    let q = Quat::default();
    outp[0] = m.x_axis;
    outp[1] = m.y_axis;
    outp[2] = m.z_axis;
    outp[3] = m.w_axis;
    outp[4] = Vec4::new(q.x, q.y, q.z, q.w);
    outp[5] = Vec4::default();
    outp[6] = Mat4::ZERO.w_axis;
}
"""


@pytest.mark.parametrize("target", ("native", *VALUE_TARGETS))
def test_matrix_and_quaternion_defaults_write_identity(tmp_path, target):
    buffers = [("f", [33.0] * 32)]
    if target == "native":
        result = run_code(tmp_path, "rust", _KERNEL, buffers, 1)
    else:
        result = kernel_values(tmp_path, _KERNEL, target, buffers, 1, ".rs")
    identity = [float(i == j) for i in range(4) for j in range(4)]
    assert result == [identity + [0.0, 0.0, 0.0, 1.0] + [0.0] * 8 + [33.0] * 4]
