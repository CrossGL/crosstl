"""Rust input translates glam's affine transforms, which CrossGL has no type for, as structures with functions.

:data:`COMPUTED` is what glam 0.34.1 itself computes for :data:`PROGRAM`, built with rustc for the host.
"""

from __future__ import annotations

import re
import struct

import pytest

from tests.test_backend.test_rust.test_rust_input_exact_semantics import float_kernel
from tests.test_backend.test_rust.test_rust_input_round_trip import translate
from tests.test_backend.test_rust.vulkan_values import computed_words
from tools.coverage import validators

PROGRAM = """#![no_std]
use spirv_std::glam::*;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main_cs(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] fin: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let q = Quat::from_axis_angle(Vec3::new(0.6,0.0,0.8), fin[0]);
    let t = Vec3::new(1.0,2.0,3.0);
    let a = Affine3A::from_scale_rotation_translation(Vec3::new(1.0,2.0,-0.5), q, t);
    let p = a.transform_point3(Vec3::new(fin[1],0.5,-1.0));
    let v = a.transform_vector3(Vec3::new(fin[1],0.5,-1.0));
    let b = a.inverse();
    let r = b.transform_point3(p);
    let mut c = a * b * Affine3A::from_rotation_y(fin[1]);
    c *= Affine3A::from_translation(Vec3::X);
    let m = Mat4::from(c);
    let w = m * Vec4::new(1.0,2.0,3.0,1.0);
    let n = m * a;
    let k = Affine3A::from_mat4(n);
    outp[0]=p.x;
    outp[1]=p.y;
    outp[2]=p.z;
    outp[3]=v.x;
    outp[4]=v.y;
    outp[5]=v.z;
    outp[6]=r.x;
    outp[7]=r.y;
    outp[8]=r.z;
    outp[9]=w.x;
    outp[10]=w.y;
    outp[11]=w.z;
    outp[12]=w.w;
    outp[13]=n.x_axis.y;
    outp[14]=k.matrix3.y_axis.z;
    outp[15]=k.translation.y;
    let (s2, q2, t2) = Affine3A::from_scale_rotation_translation(Vec3::new(1.0,2.0,0.5), q, t).to_scale_rotation_translation();
    outp[16]=s2.y;
    outp[17]=q2.w;
    outp[18]=q2.x;
    outp[19]=t2.z;
    outp[20]=if a.abs_diff_eq(b, 0.1) { 1.0 } else { 2.0 };
    outp[21]=if a.is_finite() { 1.0 } else { 0.0 };
    outp[22]=Affine3A::IDENTITY.matrix3.x_axis.x;
    let d = Affine2::from_scale_angle_translation(Vec2::new(2.0,3.0), fin[0], Vec2::new(5.0,6.0));
    let e = d.inverse() * d;
    let g = d.transform_point2(Vec2::new(1.0,fin[1]));
    let h = d.transform_vector2(Vec2::ONE);
    outp[23]=e.matrix2.x_axis.x;
    outp[24]=g.x;
    outp[25]=g.y;
    outp[26]=h.x;
    outp[27]=h.y;
    let (s3, an, t3) = d.to_scale_angle_translation();
    outp[28]=s3.x;
    outp[29]=an;
    outp[30]=t3.y;
    let m3 = Mat3::from(d);
    outp[31]=(m3 * Vec3::ONE).y;
}
"""
COMPUTED = [
    -0.56329,
    1.90159,
    3.69746,
    -1.56329,
    -0.09841,
    0.69746,
    -1.3,
    0.5,
    -1,
    -2.35568,
    2,
    2.72961,
    1,
    0.51537,
    -0.78639,
    2,
    2,
    0.93937,
    0.20574,
    3,
    2,
    1,
    1,
    1,
    9.04213,
    4.30555,
    -0.40297,
    3.58296,
    2,
    0.7,
    6,
    9.58296,
]


def test_affine_transforms_compute_what_glam_computes(tmp_path):
    words = computed_words(tmp_path, PROGRAM, (0.7, -1.3), len(COMPUTED))
    values = struct.unpack(f"<{len(words)}f", struct.pack(f"<{len(words)}I", *words))
    assert values == pytest.approx(COMPUTED, abs=2e-5)


@pytest.mark.parametrize(
    "target", ["glsl", "hlsl", "metal", "wgsl", "cuda", "hip", "rust"]
)
def test_a_program_with_affine_transforms_compiles(target):
    code = translate(PROGRAM, target)
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("name", ["Affine3", "Affine3A", "DAffine3"])
def test_only_the_functions_a_program_uses_are_written(name):
    vector = "DVec3" if name.startswith("D") else "Vec3"
    crossgl = translate(
        float_kernel(f"""    let t = {name}::from_translation({vector}::X);
    outp[i] = (t * t).transform_point3({vector}::Y).x as f32;"""),
        "cgl",
    )
    assert f"struct {name}" in crossgl
    functions = set(re.findall(rf"{name}_(\w+)\(", crossgl))
    assert functions == {"from_translation", "mul", "transform_point3"}


def test_a_structure_named_like_an_affine_transform_is_the_programs_own():
    crossgl = translate(
        float_kernel(
            "    outp[i] = Affine2 { angle: fin[i] }.half();",
            """#[derive(Clone, Copy)]
struct Affine2 { angle: f32 }
impl Affine2 { fn half(self) -> f32 { self.angle * 0.5 } }
""",
        ),
        "cgl",
    )
    assert "matrix2" not in crossgl
    assert crossgl.count("struct Affine2") == 1
