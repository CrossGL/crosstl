"""Metal's and OpenCL C's fixed-width integer functions become CrossGL helpers where a target lacks them.

``tests/conformance/cases/m_fixed_width_functions`` and its 64-bit counterpart execute the helpers; these tests pin
the rewriting.
"""

import re

import pytest

import crosstl
from crosstl.translator.semantics.builtin_function_names import BUILTIN_FUNCTION_NAMES
from crosstl.translator.semantics.fixed_width_math import (
    FUNCTIONS,
    PREFIX,
    FixedWidthMathError,
)

TARGETS = [
    "opengl",
    "directx",
    "vulkan",
    "wgsl",
    "slang",
    "rust",
    "cuda",
    "hip",
    "mojo",
]
CALLS = """
o[0] = addsat(a, b) + subsat(a, b) + madsat(a, b, a) + mulhi(a, b) + madhi(a, b, a) + hadd(a, b) + rhadd(a, b)
    + rotate(a, b) + mul24(a, b) + mad24(a, b, a);
u[0] = absdiff(a, b) + absdiff(p, q) + mulhi(p, q) + rotate(p, q);
ivec3 v = addsat(ivec3(a, b, 7), ivec3(b, a, 9));
o[1] = v.y;
"""


def program(body, functions=""):
    return f"""
shader FixedWidth {{
    {functions}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        RWStructuredBuffer<int> o @binding(0);
        RWStructuredBuffer<uint> u @binding(1);
        void main() {{
            int a = o[2];
            int b = o[3];
            uint p = u[2];
            uint q = u[3];
            {body}
        }}
    }}
}}
"""


def translate(tmp_path, source, backend, name="fixed_width.cgl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_the_names_are_crossgl_builtins():
    assert set(FUNCTIONS) <= BUILTIN_FUNCTION_NAMES


@pytest.mark.parametrize("target", TARGETS)
def test_calls_translate(tmp_path, target):
    generated = translate(tmp_path, program(CALLS), target)
    if target == "vulkan":
        assert generated.count("OpFunctionCall") >= 12
        return
    for name in FUNCTIONS:
        assert not re.search(rf"(?<![\w.]){name}\s*\(", generated), name
    assert f"{PREFIX}addsat_i32(" in generated
    assert f"{PREFIX}addsat_i32_v3(" in generated


def test_metal_calls_its_own_functions(tmp_path):
    generated = translate(tmp_path, program(CALLS), "metal")
    assert PREFIX not in generated
    assert "addsat(a, b)" in generated


def test_narrow_operands_compute_in_32_bits(tmp_path):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void k(device short* s [[buffer(0)]], device uchar* c [[buffer(1)]]) {
        s[0] = addsat(s[1], s[2]);
        c[0] = absdiff(c[1], c[2]);
    }
    """
    generated = translate(tmp_path, source, "cuda", "narrow.metal")
    assert f"int {PREFIX}addsat_i16(int a, int b)" in generated
    assert "min(a + b, 32767)" in generated.replace("(a + b)", "a + b")
    assert f"{PREFIX}absdiff_u8(" in generated


def test_a_high_product_is_wide_where_64_bits_are_always_there(tmp_path):
    source = program("u[0] = mulhi(p, q);")
    assert ">> 16" not in translate(tmp_path, source, "cuda")
    assert ">> 16" in translate(tmp_path, source, "opengl")


def test_opencl_functions_translate(tmp_path):
    source = """
    kernel void k(global int *o, global uint *u) {
        o[0] = add_sat(o[1], o[2]) + mad_hi(o[1], o[2], o[3]);
        u[0] = mul_hi(u[1], u[2]) + abs_diff(o[1], o[2]);
    }
    """
    generated = translate(tmp_path, source, "opengl", "sat.cl")
    for name in ("addsat_i32", "madhi_i32", "mulhi_u32", "absdiff_i32"):
        assert f"{PREFIX}{name}(" in generated


def test_a_program_function_of_the_same_name_is_called(tmp_path):
    functions = "uint rotate(uint x, uint n) { return (x << n) | (x >> (32u - n)); }"
    generated = translate(tmp_path, program("u[0] = rotate(p, q);", functions), "wgsl")
    assert PREFIX not in generated


def test_a_reserved_name_is_refused(tmp_path):
    functions = f"int {PREFIX}addsat_i32(int a, int b) {{ return a; }}"
    source = program(f"o[0] = addsat(a, {PREFIX}addsat_i32(a, b));", functions)
    with pytest.raises(FixedWidthMathError, match="reserved"):
        translate(tmp_path, source, "opengl")
