"""``abs``, ``sign`` and the counts of bits of unsigned numbers, from languages and for targets that differ in them.

HLSL's ``abs`` and ``sign`` take a ``uint``, GLSL's and SPIR-V's do not. CrossGL's ``bitCount`` gives an ``int`` as GLSL's
does, Metal's ``popcount`` the type of its operand.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HLSL = """
RWStructuredBuffer<uint> o : register(u1);
StructuredBuffer<uint> a : register(t0);
[numthreads(1, 1, 1)] void main() {
  uint u = a[0]; int i = int(a[1]); uint3 v = uint3(u, 0, 5);
  o[0] = abs(u);
  o[1] = sign(u);
  o[2] = sign(u) - 2 < 0 ? 1 : 0;
  o[3] = dot(abs(v), uint3(0, 1, 1));
  int3 s = sign(v);
  o[4] = s.x * 100 + s.y * 10 + s.z;
  o[5] = abs(i) + sign(i);
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void main0(device const uint* a [[buffer(0)]], device uint* o [[buffer(1)]]) {
  uint u = a[0]; int i = int(a[1]); uint2 v = uint2(u, 3); ushort s = ushort(a[2]); ulong l = ulong(u) << 8;
  o[0] = popcount(u) < i ? 1u : 0u;
  o[1] = popcount(u) - 60u > 5u ? 1u : 0u;
  o[2] = popcount(v).y < i ? 1u : 0u;
  o[3] = popcount(s) > i ? 1u : 0u;
  o[4] = popcount(i) > i ? 1u : 0u;
  o[5] = popcount(l) - 60ul > 5ul ? 1u : 0u;
}
"""
INPUTS = [3000000000, 0xFFFFFFFF, 7]
ONES = bin(3000000000).count("1")


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_hlsl_magnitudes_of_unsigned_numbers(tmp_path, target):
    buffers = [("I", INPUTS), ("I", [77] * 6)]
    values = kernel_values(tmp_path, HLSL, target, buffers, 1, ".hlsl", True)
    assert values[1] == [3000000000, 1, 1, 5, 101, 0]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_metal_counts_bits_in_the_type_of_the_operand(tmp_path, target):
    assert ONES < 60
    buffers = [("I", INPUTS), ("I", [77] * 6)]
    values = kernel_values(tmp_path, METAL, target, buffers, 1)
    assert values[1] == [1, 1, 1, 1, 1, 1]


def _translated(tmp_path, source, suffix, target):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), target, format_output=False)
    return " ".join(code.split())


def test_metal_output_counts_bits_as_glsl_does(tmp_path):
    source = """
#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { uint a[4]; };
void main() { uint u = a[0]; int i = int(a[1]); a[2] = bitCount(u) < i ? 1u : 0u; a[3] = uint(bitCount(u)); }
"""
    code = _translated(tmp_path, source, ".comp", "metal")
    assert "int(popcount(u)) < i" in code
    assert "= popcount(u)" in code


def test_metal_popcount_is_read_and_written_in_its_type(tmp_path):
    code = _translated(tmp_path, METAL, ".metal", "metal")
    assert "popcount(u) < uint(i)" in code
    assert "popcount(i) > i" in code


@pytest.mark.parametrize("target", ["opengl", "wgsl", "slang", "vulkan"])
def test_functions_of_the_program_keep_their_calls(tmp_path, target):
    source = """shader Own {
    uint sign(uint value) { return value + 9u; }
    buffer uint* o;
    compute { layout(local_size_x = 1) in; void main() { o[0] = sign(o[1]); } }
}"""
    code = _translated(tmp_path, source, ".cgl", target)
    assert "min" not in code.lower()
    assert "9" in code


def test_dxc_gets_the_sign_of_a_16_bit_integer_as_int(tmp_path):
    source = """
RWStructuredBuffer<int> o : register(u1);
[numthreads(1, 1, 1)] void main() { int16_t2 v = int16_t2(o[1], 3); o[0] = sign(v.x) + sign(v).y; }
"""
    code = _translated(tmp_path, source, ".hlsl", "directx")
    assert "sign(int(v.x))" in code
    assert "sign(int2(v)).y" in code
