"""The types of integer expressions: function constants, narrow vectors, and operands with side effects."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators


def _translate(tmp_path, source, suffix, target="metal"):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "metal" and validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code
    return code


STEPS = """#include <metal_stdlib>
using namespace metal;
constant int width [[function_constant(0)]];
kernel void k(device const char* bytes [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]], ushort lane [[simdgroup_index_in_threadgroup]]) {
    device const float* row = (device const float*)(bytes + 4 * i);
    row += lane * (8 * width);
    o[i] = row[0];
    for (int j = 0; j < 4; ++j) { row += 8 * (2 * width); o[i + j] = row[1]; }
}
"""


def test_a_pointer_moves_by_a_product_with_a_function_constant(tmp_path):
    """llama.cpp's attention kernels were refused: the product counted as a ``float``."""
    code = _translate(tmp_path, STEPS, ".metal")
    assert "* (8 * width);" in code and "row += 8 * (2 * width);" in code, code


OVERLOADS = """#include <metal_stdlib>
using namespace metal;
uint size_of(char2 value) { return 1; }
uint size_of(int2 value) { return 4; }
kernel void k(device int* i [[buffer(0)]], device int* o [[buffer(1)]]) {
    char3 a = char3(char(i[0]), char(i[1]), char(i[2]));
    char2 b = char2(5, 3);
    o[0] = size_of(b * b);
    o[1] = size_of(a.xy / b);
    o[2] = size_of(b << b);
    o[3] = size_of(int2(b) * int2(b));
    char2 least = b * min(b, a.yx / b);
    o[4] = least.x;
    o[5] = least.y;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx"])
def test_operations_on_two_narrow_metal_vectors_keep_their_type(tmp_path, target):
    """``char2 * char2`` was read as an ``int2``: a call took the wrong overload, and ``min`` was refused."""
    buffers = [("i", (90, -128, 1)), ("i", (0,) * 6)]
    results = kernel_values(tmp_path, OVERLOADS, target, buffers, 1)
    assert list(results[1]) == [1, 1, 1, 4, 5 * -25, 3 * 3]


HLSL = """
RWStructuredBuffer<int> i : register(u0);
RWStructuredBuffer<int> o : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  int16_t a = int16_t(i[0]), b = int16_t(i[1]);
  o[0] = a++ + b;
  o[1] = a + ++b;
  o[2] = (a += 5) + b;
  o[3] = (a++) * int16_t(3);
  o[4] = -(a = -32768);
}
"""


@pytest.mark.parametrize("target", ["metal", "vulkan", "directx"])
def test_16_bit_sums_wrap_when_an_operand_has_a_side_effect(tmp_path, target):
    values = 30000, 20000
    if target == "metal":
        code = re.sub(r"\s", "", _translate(tmp_path, HLSL, ".hlsl"))
        # Metal adds two ``short`` in ``int``, HLSL in 16 bits.
        for index, sign in enumerate("+++*-"):
            assert re.search(rf"o\[{index}\]=(?:int\()?short\(", code), code
        return
    results = kernel_values(
        tmp_path, HLSL, target, [("i", values), ("i", (0,) * 5)], 1, ".hlsl"
    )
    sums = 50000, 50002, 50007, 30006 * 3, 32768
    assert list(results[1]) == [(s + 0x8000) % 0x10000 - 0x8000 for s in sums]


COMPONENTS = """
struct Pair { int16_t2 v; int16_t many[2]; };
RWStructuredBuffer<uint> i : register(u0);
RWStructuredBuffer<uint> o : register(u1);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  int16_t2 pairs[3];
  pairs[2] = int16_t2(int16_t(i[0]), int16_t(i[1]));
  Pair s[2];
  s[1].v = pairs[2];
  s[1].many[0] = 4;
  s[1].many[1] = 9;
  o[0] = pairs[2].y * i[2];
  o[1] = (i[0] > 1 ? uint(7) : pairs[i[0]].x * uint(5));
  o[2] = s[1].v.y * i[2] + s[1].many[1] * i[0];
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_a_component_of_an_array_element_is_a_number(tmp_path, target):
    """``pairs[2].y * i[2]`` became ``uint(pairs[2].y[0])``, as if the component had the extent of the array."""
    results = kernel_values(
        tmp_path, COMPONENTS, target, [("I", (2, 3, 5)), ("I", (0,) * 3)], 1, ".hlsl"
    )
    assert list(results[1]) == [15, 7, 15 + 18]


MIX = """
shader Narrow {
    RWStructuredBuffer<int> i @ binding(0);
    RWStructuredBuffer<int> o @ binding(1);
    compute {
        void main() {
            i16vec3 a = i16vec3(int16_t(i[0]), int16_t(i[1]), int16_t(i[2]));
            i16vec3 b = mix(a, -a, lessThan(a, i16vec3(int16_t(4))));
            o[0] = int(b.x); o[1] = int(b.y); o[2] = int(b.z);
        }
    }
}
"""


@pytest.mark.parametrize("target", ["metal", "vulkan", "directx"])
def test_mix_with_a_boolean_vector_selects_narrow_vectors(tmp_path, target):
    """``mix(i16vec3, i16vec3, bvec3)`` was refused in Metal and HLSL output."""
    if target == "metal":
        assert "select(" in _translate(tmp_path, MIX, ".cgl")
        return
    buffers = [("i", (3, 300, -40)), ("i", (0,) * 3)]
    results = kernel_values(tmp_path, MIX, target, buffers, 1, ".cgl")
    assert list(results[1]) == [-3, 300, 40]
