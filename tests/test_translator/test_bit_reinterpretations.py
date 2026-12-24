"""Bit casts and packing functions of 16- and 64-bit values in every target that has the types."""

import pytest

import crosstl
from tools.coverage import validators

HEADER = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint a[]; };
"""
BODIES = {
    "packInt2x32": "int64_t v = packInt2x32(ivec2(a[0], a[1])); a[0] = uint(v >> 32);",
    "unpackInt2x32": "ivec2 v = unpackInt2x32(int64_t(a[0])); a[0] = uint(v.y);",
    "packUint2x32": (
        "uint64_t v = packUint2x32(uvec2(a[0], a[1])); a[0] = uint(v >> 32);"
    ),
    "unpackUint2x32": "uvec2 v = unpackUint2x32(uint64_t(a[0])); a[0] = v.y;",
    "packInt2x16": "int v = packInt2x16(i16vec2(a[0], a[1])); a[0] = uint(v);",
    "unpackInt2x16": "i16vec2 v = unpackInt2x16(int(a[0])); a[0] = uint(v.y);",
    "packUint2x16": "uint v = packUint2x16(u16vec2(a[0], a[1])); a[0] = v;",
    "unpackUint2x16": "u16vec2 v = unpackUint2x16(a[0]); a[0] = uint(v.y);",
    "packInt4x16": "int64_t v = packInt4x16(i16vec4(a[0])); a[0] = uint(v >> 32);",
    "unpackInt4x16": "i16vec4 v = unpackInt4x16(int64_t(a[0])); a[0] = uint(v.y);",
    "packUint4x16": "uint64_t v = packUint4x16(u16vec4(a[0])); a[0] = uint(v >> 32);",
    "unpackUint4x16": "u16vec4 v = unpackUint4x16(uint64_t(a[0])); a[0] = uint(v.y);",
    "packFloat2x16": "uint v = packFloat2x16(f16vec2(float(a[0]), 1.0)); a[0] = v;",
    "unpackFloat2x16": "f16vec2 v = unpackFloat2x16(a[0]); a[0] = uint(v.y);",
    "float16BitsToInt16": (
        "int16_t v = float16BitsToInt16(float16_t(float(a[0]))); a[0] = uint(v);"
    ),
    "halfBitsToUint16": (
        "uint16_t v = halfBitsToUint16(float16_t(float(a[0]))); a[0] = uint(v);"
    ),
    "int16BitsToFloat16": (
        "float16_t v = int16BitsToFloat16(int16_t(a[0])); a[0] = uint(v);"
    ),
    "uint16BitsToHalf": (
        "float16_t v = uint16BitsToHalf(uint16_t(a[0])); a[0] = uint(v);"
    ),
    "doubleBitsToInt64": (
        "int64_t v = doubleBitsToInt64(double(a[0])); a[0] = uint(v >> 32);"
    ),
    "doubleBitsToUint64": (
        "u64vec2 v = doubleBitsToUint64(dvec2(a[0], a[1])); a[0] = uint(v.y);"
    ),
    "int64BitsToDouble": "double v = int64BitsToDouble(int64_t(a[0])); a[0] = uint(v);",
    "uint64BitsToDouble": (
        "double v = uint64BitsToDouble(uint64_t(a[0])); a[0] = uint(v);"
    ),
    "pack16": "uint16_t v = pack16(u8vec2(a[0], a[1])); a[0] = uint(v);",
    "pack32": "a[0] = pack32(u8vec4(a[0], a[1], a[2], a[3])) + pack32(u16vec2(a[0]));",
    "pack64": "uint64_t v = pack64(uvec2(a[0], a[1])); a[0] = uint(v >> 32);",
    "unpack8": "i8vec4 v = unpack8(int(a[0])); a[0] = uint(int(v.y));",
    "unpack16": "u16vec4 v = unpack16(uint64_t(a[0])); a[0] = uint(v.y);",
    "unpack32": "uvec2 v = unpack32(uint64_t(a[0])); a[0] = v.y;",
}
LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}


def translate(tmp_path, source, target, suffix="comp"):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, "compute")
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang"])
@pytest.mark.parametrize("name", sorted(BODIES))
def test_functions_translate(tmp_path, name, target):
    code = translate(tmp_path, HEADER + f"void main() {{ {BODIES[name]} }}\n", target)
    assert target == "vulkan" or f" = {name}(" not in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
def test_global_values(tmp_path, target):
    source = HEADER + (
        "const uint64_t SEED = packUint2x32(uvec2(1u, 2u));\n"
        "int64_t other = doubleBitsToInt64(1.5lf);\n"
        "void main() { a[0] = uint(SEED >> 32) + uint(other >> 32); }\n"
    )
    code = translate(tmp_path, source, target)
    if target == "opengl":
        # A constant calls no function.
        assert "SEED = ((uint64_t(uvec2(1u, 2u).y) << 32u)" in code


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    source = HEADER + (
        "uint pack32(uint v) { return v + 1u; }\n"
        "void main() { a[0] = pack32(a[1]); }\n"
    )
    code = translate(tmp_path, source, "opengl")
    assert "cgl_rule_bits_" not in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
@pytest.mark.parametrize(
    "suffix,source",
    [
        (
            "cu",
            'extern "C" __global__ void f(double* a, long long* b) {\n'
            "    b[0] = __double_as_longlong(a[0]);\n"
            "    a[1] = __longlong_as_double(b[0] + 1);\n}\n",
        ),
        (
            "cl",
            "#pragma OPENCL EXTENSION cl_khr_fp64 : enable\n"
            "__kernel void f(__global double* a, __global long* b) {\n"
            "    b[0] = as_long(a[0]) >> 4;\n}\n",
        ),
    ],
)
def test_other_languages(tmp_path, suffix, source, target):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "doubleBitsToLong" not in code and "longBitsToDouble" not in code


def test_rust_bits_of_a_double_are_unsigned(tmp_path):
    source = (
        "#![no_std]\nuse spirv_std::glam::*;\nuse spirv_std::spirv;\n"
        "#[spirv(compute(threads(1)))]\n"
        "pub fn f(#[spirv(storage_buffer, descriptor_set = 0, binding = 0)] a: &[f64],\n"
        "         #[spirv(storage_buffer, descriptor_set = 0, binding = 1)] b: &mut [u64]) {\n"
        "    b[0] = a[0].to_bits() >> 4;\n}\n"
    )
    code = translate(tmp_path, source, "opengl", suffix="rs")
    assert "uint64_t(cgl_rule_bits_doubleBitsToInt64(a[0])) >> 4" in code
