"""``f32`` methods and ``spirv_std::float`` functions that CrossGL has no built-in for."""

import math
import re

import pytest

import crosstl
from crosstl.backend.Rust.core_functions import FLOAT_TEMPLATES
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
    text = re.sub(r"\bfloat ", "", text).replace("||", "or").replace("!(", "not (")
    text = re.sub(r"if \((.*)\) { return (.*); }", r"if \1: return \2", text)
    text = re.sub(r"if \((.*)\) {", r"if \1:", text).replace("  }", "")
    text = re.sub(
        r"return x < 0.0 \? -root : root", "return -root if x < 0.0 else root", text
    )
    scope = {
        "pow": pow,
        "exp": math.exp,
        "log": math.log,
        "isinf": math.isinf,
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
