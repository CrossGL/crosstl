"""Conversions between ``bool`` and numbers that the source language leaves out are written for each target.

HLSL, MSL and the C languages read a number as a truth value (``if (x & 1)``) and a ``bool`` as 0 or 1 (``n + (a > b)``).
WGSL, Rust, Mojo, SPIR-V and GLSL compile neither. The case ``h_bool_numbers`` in ``tests/conformance`` compares the
values; the tests here check the text and compile it with the tools that are installed.
"""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.bool_number_conversions import (
    write_bool_number_conversions,
)
from tools.coverage import validators

HLSL = """
RWStructuredBuffer<uint> r : register(u0);
RWStructuredBuffer<float> f : register(u1);
static const float LUT[3] = {1.5, 2.5, 3.5};
bool odd(uint x) { return x & 1; }
uint less(float a, float b) { return a < b; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint x = r[id.x];
    int m = (int)r[id.x + 1];
    float g = f[id.x];
    bool a = x & 1;
    bool b = x > 1;
    BODY
}
"""
# The commands that check each target's output, run where their tool is installed.
CHECKS = {
    "wgsl": [["naga", "out.wgsl"]],
    "opengl": [["glslangValidator", "-S", "comp", "out.opengl"]],
    "directx": [["dxc", "-T", "cs_6_6", "-Vd", "-E", "CSMain", "out.directx"]],
    "slang": [
        ["slangc", "out.slang", "-target", "spirv", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.2", "out.spv"],
    ],
    "vulkan": [
        ["spirv-as", "out.vulkan", "-o", "out.spv"],
        ["spirv-val", "--target-env", "vulkan1.2", "out.spv"],
    ],
    "mojo": [["mojo", "build", "--emit", "object", "-o", "out.o", "out.mojo"]],
}


def installed(program):
    # Perl's Mojolicious installs another program called mojo.
    return validators.command("mojo") if program == "mojo" else shutil.which(program)


def flat(text):
    return " ".join(text.split())


def translate(tmp_path, body, target, source=HLSL, suffix=".hlsl"):
    path = tmp_path / f"probe{suffix}"
    path.write_text(source.replace("BODY", body), encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    commands = CHECKS.get(target, [])
    if all(installed(command[0]) for command in commands):
        (tmp_path / f"out.{target}").write_text(code, encoding="utf-8")
        for command in commands:
            done = subprocess.run(
                command, cwd=tmp_path, capture_output=True, text=True, timeout=120
            )
            assert done.returncode == 0, done.stdout + done.stderr + code
    return flat(code)


# Every statement of HLSL that converts, with its WGSL and Mojo spellings.
STATEMENTS = {
    "if": ("if (x & 4) r[0] = 1;", "if (bool((x & 4)))", "if Bool((x & 4)):"),
    "float-if": ("if (g) r[0] = 1;", "if (bool(g))", "if Bool(g):"),
    "while": ("while (x >> 1) x >>= 1;", "while (bool((x >> 1)))", "while Bool("),
    "do": ("do { m--; } while (m);", "break if !bool(m);", "if not Bool(m):"),
    "for": ("for (int i = 3; i; i--) x++;", "; bool(i); ", "while Bool(i):"),
    "ternary": ("f[0] = m ? g : 2.0;", "select(2.0, g, bool(m))", "g if Bool(m) else"),
    "not": ("b = !x;", "b = !bool(x);", "b = (not Bool(x))"),
    "and": ("b = x && a;", "b = (bool(x) && a);", "b = (Bool(x) and a)"),
    "or": ("b = a || g;", "b = (a || bool(g));", "b = (a or Bool(g))"),
    "store": ("b = x & 2;", "b = bool((x & 2));", "b = Bool((x & 2))"),
    "return": ("b = odd(x);", "return bool((x & 1));", "return Bool((x & 1))"),
    "add": ("f[0] = g + a;", "(g + f32(a))", "(g + Float32(Int(a)))"),
    "compare": ("b = a == x;", "(u32(a) == x)", "(UInt32(a) == x)"),
    "bitwise": ("r[0] = x | b;", "(x | u32(b))", "(x | UInt32(b))"),
    "bools": (
        "m = a + b;",
        "(i32(a) + i32(b))",
        "(asuint(Int32(a)) + asuint(Int32(b)))",
    ),
    "minus": ("m = -b;", "m = -i32(b);", "(0 - asuint(Int32(b)))"),
    "both-bitwise": (
        "m = (a & b) + 3;",
        "(i32((a & b)) + 3)",
        "asuint(Int32((a & b)))",
    ),
    "index": ("f[0] = LUT[a + b];", "LUT[(i32(a) + i32(b))]", "LUT["),
    "built-in": ("r[0] = max(b, x);", "max(u32(b), x)", "max(UInt32(b), x)"),
    "compound": ("m += a;", "m += i32(a);", "asuint(Int32(a))"),
    "bool-compound": (
        "a &= x;",
        "a = bool((u32(a) & x));",
        "a = Bool((UInt32(a) & x))",
    ),
}


@pytest.mark.parametrize("name", STATEMENTS)
def test_wgsl_and_mojo_write_the_conversion(tmp_path, name):
    statement, wgsl, mojo = STATEMENTS[name]
    assert wgsl in translate(tmp_path, statement, "wgsl")
    assert mojo in translate(tmp_path, statement, "mojo")


@pytest.mark.parametrize("target", ["directx", "opengl", "slang", "vulkan"])
def test_other_targets_compile(tmp_path, target):
    translate(tmp_path, "\n".join(s for s, _, _ in STATEMENTS.values()), target)


def test_switch_selects_on_an_integer(tmp_path):
    body = "switch (a & b) { case 0: r[0] = 5; break; default: r[0] = 6; break; }"
    assert "switch (i32((a & b)))" in translate(tmp_path, body, "wgsl")
    assert "switch (int((int(a) & int(b))))" in translate(tmp_path, body, "opengl")


def test_vectors_convert_by_component(tmp_path):
    body = "bool3 v = uint3(x, 2, 3) & 3; int3 n = v + 1; f[0] = dot((float3)v, g);"
    code = translate(tmp_path, body, "wgsl")
    assert "var v: vec3<bool> = vec3<bool>(" in code
    assert "(vec3<i32>(v) + 1)" in code


def test_arithmetic_on_two_bools_is_an_int_in_hlsl_output(tmp_path):
    # ``a + b`` is 2 for two true operands; it was written as ``(... + ...) != 0u``, which is 1.
    code = translate(tmp_path, "r[0] = a + b; f[0] = LUT[a + b];", "directx")
    assert "!= 0u" not in code
    assert "LUT[int((uint(int(a)) + uint(int(b))))]" in code


def test_a_bool_choice_is_a_bool(tmp_path):
    # The product is wrapped as unsigned, and HLSL has no asuint(bool).
    code = translate(tmp_path, "r[0] = (a ? b : !b) * 7;", "directx")
    assert "asuint((a ? b : !b))" not in code


def test_metal_source(tmp_path):
    source = """
    #include <metal_stdlib>
    using namespace metal;
    kernel void probe(device uint* r [[buffer(0)]], uint i [[thread_position_in_grid]])
    {
        uint x = r[i];
        bool set = x & 4;
        r[i] = (x & 1 ? 3 : 4) + set + (x > 7) * 2;
        while (x) { x >>= 1; r[i + 1] += set; }
    }
    """
    for target in ("wgsl", "opengl", "vulkan", "directx", "slang", "mojo"):
        code = translate(tmp_path, "", target, source, ".metal")
        if target == "wgsl":
            assert ": bool = bool((x & 4));" in code
            assert "while (bool(x))" in code


def test_operands_of_unknown_type_and_c_targets_are_left_alone():
    source = """shader S { compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() { bool b = true; int n = b + 1; if (unknown(n)) { n = 2; } }
    } }"""

    def program():
        return Parser(Lexer(source).tokens).parse()

    for target in ("metal", "cuda", "hip", "opencl", "cgl"):
        assert write_bool_number_conversions(program(), target) == 0
    assert write_bool_number_conversions(program(), "wgsl") == 1
