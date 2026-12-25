"""The constants of ``core`` and glam's swizzles, whose results keep their types (Rust input)."""

import pytest

from crosstl.backend.Rust.RustCrossGLCodeGen import RustToCrossGLConverter
from crosstl.backend.Rust.RustLexer import RustLexer
from crosstl.backend.Rust.RustParser import RustParser
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = """#![no_std]
use spirv_std::{spirv, glam::{UVec2, UVec3, Vec2, Vec3, Vec4, Vec3Swizzles, Vec4Swizzles}};
"""
KERNEL = HEADER + """
use core::f32::consts::{PI, FRAC_1_PI};
#[spirv(compute(threads(1)))]
pub fn main_cs(#[spirv(global_invocation_id)] id: UVec3, #[spirv(workgroup_id)] w: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] v: &[Vec4]) {
    let a = id.xy().as_vec2();
    let c = v[0].xyz().yx() + a + (id.xy() + w.xy()).as_vec2();
    let d = v[0].wzyx().truncate().as_ivec3();
    o[0] = c.x + d.y as f32;
    o[1] = PI * FRAC_1_PI + std::f32::consts::TAU / core::f32::consts::PI;
    o[2] = 5.0 / f32::INFINITY + f32::MAX.min(1.0) + f32::MIN.max(-3.0);
    o[3] = u32::BITS as f32 + Vec2::MAX.min(Vec2::ONE).x + Vec3::NEG_INFINITY.max(Vec3::ONE).z;
    let e = v[0].with_yz(Vec2::new(8.0, 9.0)).with_x(7.0);
    o[4] = e.x * 1000.0 + e.y * 100.0 + e.z * 10.0 + e.w;
    o[5] = (UVec2::new(3, 4).with_x(5).xx().as_vec2() * 0.5).y;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    values, _ = kernel_values(
        tmp_path,
        KERNEL,
        target,
        [("f", [0.0] * 6), ("f", [1.0, 2.0, 3.0, 4.0])],
        1,
        suffix=".rs",
    )
    assert list(values) == pytest.approx([5.0, 3.0, -2.0, 34.0, 7894.0, 2.5])


def _crossgl(body, uses="", items=""):
    source = (
        HEADER
        + uses
        + items
        + "#[spirv(compute(threads(1)))]\npub fn main_cs(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] "
        + f"o: &mut [f32]) {{ {body} }}\n"
    )
    return RustToCrossGLConverter().generate(
        RustParser(RustLexer(source).tokenize()).parse()
    )


@pytest.mark.parametrize(
    ("path", "text"),
    (
        ("f32::MAX", "3.4028234663852886e38"),
        ("core::f32::MIN_POSITIVE", "1.1754944e-38"),
        ("f32::NAN", "uintBitsToFloat(0x7fc00000u)"),
        ("f64::EPSILON", "2.220446049250313e-16"),
        ("core::f64::consts::PI", "3.141592653589793"),
        ("std::f32::consts::LN_2", "0.6931472"),
        ("u64::MAX", "18446744073709551615ul"),
        ("i64::MIN", "(-9223372036854775807l - 1l)"),
        ("i16::MIN", "(-32768)"),
        ("usize::BITS", "32u"),
    ),
)
def test_constants_are_literals(path, text):
    assert f"= {text};" in _crossgl(f"let x = {path};")


@pytest.mark.parametrize(
    "use", ("use core::f32::consts::*;\n", "use core::f32::consts::SQRT_2;\n")
)
def test_imported_constants(use):
    assert "o[0] = 1.4142135;" in _crossgl("o[0] = SQRT_2;", use)
    # A local of the same name hides the import.
    assert "o[0] = E;" in _crossgl("let E: f32 = 1.0; o[0] = E;", use)


def test_constants_of_the_program_hide_a_glob_import():
    code = _crossgl(
        "o[0] = PI + E;", "use core::f32::consts::*;\n", "const PI: f32 = 3.0;\n"
    )
    assert "o[0] = (PI + 2.7182817);" in code
