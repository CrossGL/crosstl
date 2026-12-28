"""``f32`` methods and ``spirv_std::float`` functions that CrossGL has no built-in for."""

import math
import re
import struct

import pytest

import crosstl
from crosstl.backend.Rust.core_functions import FLOAT_TEMPLATES
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.test_backend.test_rust.test_codegen import parse_and_generate

SHADER = """
use core::num::FpCategory;
use spirv_std::num_traits::Float;
use spirv_std::spirv;
#[spirv(compute(threads(1)))]
pub fn main(
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] o: &mut [f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] u: &mut [u32],
) {
BODY
}
"""
TARGETS = ["opengl", "directx", "vulkan", "metal", "wgsl", "slang", "rust"]


def shader(body):
    return SHADER.replace("BODY", body)


def flat(body):
    return " ".join(parse_and_generate(shader(body)).split())


def translate(body, tmp_path, target):
    path = tmp_path / "core.rs"
    path.write_text(shader(body))
    return crosstl.translate(str(path), backend=target)


@pytest.mark.parametrize("target", [*TARGETS, "cuda", "hip", "mojo"])
def test_float_methods_translate(tmp_path, target):
    body = """    let v = o[1];
    o[0] = v.cbrt() + v.exp_m1() + v.ln_1p() + v.log10() + v.powi(3) + v.hypot(2.0) + v.abs_sub(1.0);
    u[0] = v.classify() as u32;
    if v.is_normal() || v.is_subnormal() || v.classify() == FpCategory::Zero { u[1] = 1; }"""
    assert translate(body, tmp_path, target)


@pytest.mark.parametrize("target", TARGETS)
def test_packing_functions_translate(tmp_path, target):
    body = """    let v = spirv_std::float::f16x2_to_vec2(u[0]) + spirv_std::float::u16x2_to_vec2_snorm(u[1])
        + spirv_std::float::u16x2_to_vec2_unorm(u[2]);
    let w = spirv_std::float::u8x4_to_vec4_snorm(u[3]) + spirv_std::float::u8x4_to_vec4_unorm(u[4]);
    u[5] = spirv_std::float::vec2_to_f16x2(v) + spirv_std::float::vec2_to_u16x2_snorm(v)
        + spirv_std::float::vec2_to_u16x2_unorm(v) + spirv_std::float::vec4_to_u8x4_snorm(w)
        + spirv_std::float::vec4_to_u8x4_unorm(w) + spirv_std::float::f32_to_f16(w.x);
    o[0] = spirv_std::float::f16_to_f32(u[6]);"""
    assert translate(body, tmp_path, target)


def test_half_conversions_use_the_low_half():
    result = flat(
        "u[0] = spirv_std::float::f32_to_f16(o[0]); o[1] = spirv_std::float::f16_to_f32(u[0]);"
    )
    assert "u[0] = packHalf2x16(vec2(o[0], 0.0));" in result
    assert "o[1] = unpackHalf2x16(u[0]).x;" in result


def test_wrapping_methods_apply_to_any_integer_expression():
    result = flat("let a = u[0]; u[1] = (a + 1).wrapping_neg().wrapping_add(5);")
    assert "u[1] = ((0u - (a + 1)) + 5);" in result


def test_category_constants_are_the_numbers_classify_gives():
    result = flat("if o[0].classify() == FpCategory::Infinite { u[0] = 1; }")
    assert "glam_float_classify(o[0]) == 1u" in result


def test_integer_decode_projection_types():
    result = flat(
        "let m = o[0].integer_decode().0; let e = o[0].integer_decode().1; let s = o[0].integer_decode().2;"
    )
    assert "uint64_t m = glam_float_integer_decode(o[0]).field0;" in result
    assert "int16_t e = glam_float_integer_decode(o[0]).field1;" in result
    assert "int8_t s = glam_float_integer_decode(o[0]).field2;" in result
    assert result.count("floatBitsToUint(x)") == 1
    assert "double_integer_decode" not in result


def test_integer_decode_respects_user_methods():
    result = parse_and_generate(
        "struct S { a: f32 } impl S { fn integer_decode(self) -> (u32, bool) { (7u32, true) } }"
        "fn take(x: S) -> u32 { x.integer_decode().0 }"
    )
    assert "return S_integer_decode(x).field0;" in result
    assert "glam_float_integer_decode" not in result


# Raw input bits, then the two words of the significand, signed exponent and sign
# from num_traits::Float::integer_decode. Keep the NaN payload and negative zero.
_DECODE = {
    "f32": [
        (0x80000000, 0, 0, -150, -1),
        (0x00000001, 2, 0, -150, 1),
        (0x007FFFFF, 0xFFFFFE, 0, -150, 1),
        (0x00800000, 0x800000, 0, -149, 1),
        (0xBFC00000, 0xC00000, 0, -23, -1),
        (0x7F800000, 0x800000, 0, 105, 1),
        (0xFFC0004D, 0xC0004D, 0, 105, -1),
    ],
    "f64": [
        (0x8000000000000000, 0, 0, -1075, -1),
        (0x0000000000000001, 2, 0, -1075, 1),
        (0x000FFFFFFFFFFFFF, -2, 0x1FFFFF, -1075, 1),
        (0x0010000000000000, 0, 0x100000, -1074, 1),
        (0xBFF8000000000000, 0, 0x180000, -52, -1),
        (0x7FF0000000000000, 0, 0x100000, 972, 1),
        (0xFFF800000000004D, 77, 0x180000, 972, -1),
    ],
}


@pytest.mark.parametrize("target", ["rust", "vulkan"])
@pytest.mark.parametrize("scalar", _DECODE)
def test_integer_decode_values(tmp_path, scalar, target):
    source = """#![no_std]
use spirv_std::{spirv, glam::UVec3, num_traits::Float};
#[spirv(compute(threads(1)))]
pub fn decode(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] x: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [i32],
) {
    let i = id.x as usize;
    let (m, e, s) = x[i].integer_decode();
    outp[i * 4] = m as i32;
    outp[i * 4 + 1] = (m >> 32) as i32;
    outp[i * 4 + 2] = e as i32;
    outp[i * 4 + 3] = s as i32;
}
""".replace("f32", scalar)
    rows = _DECODE[scalar]
    inputs = [row[0] for row in rows]
    expected = [value for row in rows for value in row[1:]]
    buffers = [("I" if scalar == "f32" else "Q", inputs), ("i", [42] * len(expected))]
    _, values = kernel_values(
        tmp_path, source, target, buffers, len(rows), suffix=".rs"
    )
    assert list(values) == expected


def test_a_function_of_the_program_keeps_its_name():
    result = parse_and_generate(
        "fn f32_to_f16(x: f32) -> u32 { x as u32 } fn g(x: f32) -> u32 { f32_to_f16(x) }"
    )
    assert "return f32_to_f16(x);" in result


def _evaluate(name, x):
    """The value the template ``name`` gives for a finite ``x``, computed in Python's binary64."""
    text = re.search(
        rf"float {name}\(float x\) {{\n(.*?)\n}}\n", FLOAT_TEMPLATES, re.S
    )[1]
    text = re.sub(r"\b(?:float|uint) ", "", text).replace("||", "or")
    text = re.sub(r"\b(0x[0-9a-f]+|[0-9]+)u\b", r"\1", text)
    text = re.sub(r"if \((.*)\) { return (.*); }", r"if \1: return \2", text)
    text = re.sub(r"if \((.*)\) {", r"if \1:", text).replace("  }", "")
    text = re.sub(
        r"return bits >= 0x80000000 \? -root : root",
        "return -root if bits >= 0x80000000 else root",
        text,
    )
    scope = {
        "pow": pow,
        "exp": math.exp,
        "log": math.log,
        "floatBitsToUint": lambda value: struct.unpack("<I", struct.pack("<f", value))[
            0
        ],
        "uintBitsToFloat": lambda bits: struct.unpack("<f", struct.pack("<I", bits))[0],
        "abs": abs,
    }
    exec(f"def function(x):\n{text.replace(';', '')}", scope)  # noqa: S102
    return scope["function"](x)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("float_cbrt", math.cbrt if hasattr(math, "cbrt") else None),
        ("float_exp_m1", math.expm1),
        ("float_ln_1p", math.log1p),
    ],
)
def test_series_keep_binary32_precision(name, expected):
    expected = expected or (lambda x: math.copysign(abs(x) ** (1 / 3), x))
    for step in range(-99, 400):
        x = step / 100 or 1e-20
        assert _evaluate(name, x) == pytest.approx(expected(x), rel=1.2e-7)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_float_roots_at_both_ends_of_binary32(tmp_path, target):
    source = """#![no_std]
use spirv_std::{spirv, glam::UVec3, num_traits::Float};
#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let i = id.x as usize;
    let x = input[i];
    outp[i * 2] = x.cbrt();
    outp[i * 2 + 1] = x.exp_m1();
}
"""
    # Binary32 words of the operands and their real cube roots rounded to nearest.
    roots = [
        (0, 0),
        (0x00000001, 0x26A14518),
        (0x00000003, 0x26E89768),
        (0x00000111, 0x2802C5D8),
        (0x00400001, 0x2A4B2FF6),
        (0x007FFFFF, 0x2A7FFFFF),
        (0x00800000, 0x2A800000),
        (0x00800001, 0x2A800000),
        (0x00900000, 0x2A852018),
        (0x41000000, 0x40000000),
        (0x7F7FFFFE, 0x54CB2FF5),
        (0x7F7FFFFF, 0x54CB2FF5),
        (0x7F800000, 0x7F800000),
    ]
    signed = [(x | sign, root | sign) for x, root in roots for sign in (0, 0x80000000)]
    inputs = [x for x, _ in signed]
    guard = 0x13579BDF
    buffers = [("I", inputs), ("I", [guard] * (2 * len(inputs) + 1))]
    before, words = kernel_values(tmp_path, source, target, buffers, len(inputs), ".rs")
    assert list(before) == inputs and words[-1] == guard
    for i, (x, expected) in enumerate(signed):
        magnitude = x & 0x7FFFFFFF
        if magnitude in (0, 0x7F800000):
            assert words[2 * i] == expected
        else:
            assert abs(int(words[2 * i]) - expected) <= 2
        if magnitude == 0:
            assert words[2 * i + 1] == x


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_ln_1p_preserves_tiny_values(tmp_path, target):
    source = """#![no_std]
use spirv_std::{spirv, glam::UVec3, num_traits::Float};
#[spirv(compute(threads(1)))]
pub fn probe(
    #[spirv(global_invocation_id)] id: UVec3,
    #[spirv(storage_buffer, descriptor_set = 0, binding = 0)] input: &[f32],
    #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] outp: &mut [f32],
) {
    let i = id.x as usize;
    outp[i] = input[i].ln_1p();
}
"""
    # The smallest subnormal, the normal boundary and both neighbors of 2^-25 all round to x.
    tiny = [
        0,
        1,
        0x111,
        0x007FFFFF,
        0x00800000,
        0x00800001,
        0x32FFFFFF,
        0x33000000,
        0x33000001,
    ]
    signed = [x | sign for x in tiny for sign in (0, 0x80000000)]
    # At +/-2^-12 the correction is thousands of ulps. Returning x here would be wrong.
    inputs = [*signed, 0x39800000, 0xB9800000]
    guard = 0x13579BDF
    buffers = [("I", inputs), ("I", [guard] * (len(inputs) + 1))]
    before, words = kernel_values(tmp_path, source, target, buffers, len(inputs), ".rs")
    assert list(before) == inputs and words[-1] == guard
    assert list(words[:-3]) == signed
    for actual, expected in zip(words[-3:-1], (0x397FF800, 0xB9800400)):
        assert abs(int(actual) - expected) <= 1
