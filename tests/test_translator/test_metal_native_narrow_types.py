"""Metal output computes 8- and 16-bit integers in Metal's own types and leaves the source's values.

Metal promotes scalars of ``char``, ``uchar``, ``short`` and ``ushort`` to ``int``, as C does, and lets vectors keep
their type. HLSL, GLSL and CrossGL keep the narrow type for both, so a scalar's result is converted back.
"""

import pytest

import crosstl
from tests.metal_compiler import compile_where_available
from tests.metal_kernel_on_cpu import run_metal_kernel
from tools.coverage import validators


def _metal(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    if validators.available("metal"):
        verdict = validators.validate("metal", code)
        assert verdict.accepted, verdict.log + code
    return code


HLSL = """
RWStructuredBuffer<int> i : register(u0);
RWStructuredBuffer<int> o : register(u1);
struct Pair { int16_t2 low; uint16_t high; };
uint16_t twice(inout uint16_t value) { value += value; return value; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
  int16_t a = int16_t(i[0]), b = int16_t(i[1]);
  uint16_t u = uint16_t(i[2]);
  int k = i[3];
  Pair p;
  p.low = int16_t2(a, b);
  p.high = u;
  o[0] = (a + b) / 2;
  o[1] = (u * u) >> 3;
  o[2] = a * k;
  o[3] = (p.low + p.low).x / 2;
  p.low *= int16_t2(3, 5);
  o[4] = p.low.y;
  o[5] = -b;
  o[6] = twice(p.high) + p.high;
  a += k;
  o[7] = a;
  o[8] = a++ + ++b;
  int2 wide = p.low * k;
  o[9] = wide.x + wide.y;
  uint16_t shifted = u;
  shifted <<= 4;
  o[10] = shifted;
  o[11] = ~u;
  int3 scaled = int3(100000, 7, -9);
  scaled /= int16_t3(3, 2, 4);
  o[12] = scaled.x + scaled.y + scaled.z;
  int16_t3 parts = int16_t3(a, b, 1);
  parts += scaled;
  o[13] = parts.x + parts.y + parts.z;
}
"""

GLSL = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer I { int i[]; };
layout(std430, binding = 1) buffer O { int o[]; };
struct Pair { i16vec2 low; uint16_t high; };
uint16_t twice(inout uint16_t value) { value += value; return value; }
void main() {
  int16_t a = int16_t(i[0]), b = int16_t(i[1]);
  uint16_t u = uint16_t(i[2]);
  int k = i[3];
  Pair p;
  p.low = i16vec2(a, b);
  p.high = u;
  o[0] = (a + b) / 2;
  o[1] = int((u * u) >> 3);
  o[2] = a * k;
  o[3] = (p.low + p.low).x / 2;
  p.low *= i16vec2(3, 5);
  o[4] = p.low.y;
  o[5] = -b;
  uint16_t doubled = twice(p.high);
  o[6] = int(doubled) + int(p.high);
  a += int16_t(k);
  o[7] = a;
  int old = a++;
  o[8] = old + int(++b);
  ivec2 wide = p.low * k;
  o[9] = wide.x + wide.y;
  uint16_t shifted = u;
  shifted <<= 4;
  o[10] = shifted;
  o[11] = int(~u);
  ivec3 scaled = ivec3(100000, 7, -9);
  scaled /= i16vec3(3, 2, 4);
  o[12] = scaled.x + scaled.y + scaled.z;
  i16vec3 parts = i16vec3(a, b, 1);
  parts += i16vec3(scaled);
  o[13] = int(parts.x) + int(parts.y) + int(parts.z);
}
"""


def _signed(value, bits=16):
    value &= (1 << bits) - 1
    return value - (1 << bits) if value >> (bits - 1) else value


def _over(value, divisor):
    quotient = abs(value) // abs(divisor)
    return quotient if (value < 0) == (divisor < 0) else -quotient


def _expected(a, b, u, k, narrow_sums):
    """What the programs above leave. HLSL adds two 16-bit numbers in 16 bits, GLSL's programs convert them first."""
    s = _signed
    results = [
        _over(s(a + b), 2),
        (u * u & 0xFFFF) >> 3,
        s(a * k, 32),
        _over(s(2 * a), 2),
    ]
    low = s(a * 3), s(b * 5)
    doubled = 2 * (2 * u & 0xFFFF)
    results += [low[1], s(-b), doubled & 0xFFFF if narrow_sums else doubled]
    a, b = s(a + k), s(b + 1)
    results += [a, s(a + b, 16 if narrow_sums else 32)]
    a = s(a + 1)
    results += [
        s(low[0] * k + low[1] * k, 32),
        u << 4 & 0xFFFF,
        ~u & 0xFFFF,
        33333 + 3 - 2,
    ]
    parts = s(a + 33333), s(b + 3), s(1 - 2)
    return results + [s(sum(parts), 16 if narrow_sums else 32)]


@pytest.mark.parametrize(
    "values", [(30000, 20000, 40000, 3), (-32768, -7, 65535, 70001)]
)
@pytest.mark.parametrize("source, suffix", [(HLSL, ".hlsl"), (GLSL, ".comp")])
def test_narrow_arithmetic_leaves_the_values_of_the_source(
    tmp_path, source, suffix, values
):
    code = _metal(tmp_path, source, suffix)
    assert "short2 low;" in code and "ushort high;" in code
    results = run_metal_kernel(tmp_path, code, [("i", values), ("i", (0,) * 14)])[1]
    assert results == _expected(*values, narrow_sums=suffix == ".hlsl"), code


STAGES = """
shader Narrow {
    struct VOut { vec4 pos @ gl_Position; i16vec2 off @ TEXCOORD0; u8vec4 tag @ TEXCOORD1; };
    struct FOut { u8vec4 a @ SV_Target0; i16vec2 b @ SV_Target1; int8_t c @ SV_Target2; };
    vertex {
        VOut main(uint16_t vid @ gl_VertexID, uint16_t iid @ gl_InstanceID) {
            VOut o;
            o.pos = vec4(float(vid));
            o.off = i16vec2(int16_t(vid));
            o.off.x += int16_t(iid);
            o.tag = u8vec4(uint8_t(iid));
            return o;
        }
    }
    fragment {
        FOut main(VOut i, uint16_t pid @ gl_PrimitiveID, uint8_t sid @ gl_SampleID) {
            FOut o;
            o.a = i.tag + u8vec4(uint8_t(pid));
            o.b = i.off;
            o.c = int8_t(sid);
            return o;
        }
    }
}
"""


def test_stage_inputs_and_outputs_have_types_that_metal_takes(tmp_path):
    path = tmp_path / "stages.cgl"
    path.write_text(STAGES)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    compile_where_available(tmp_path, code)
    # A vertex's number may be a ``ushort``, a primitive's and a sample's only a ``uint``.
    assert "ushort vid [[vertex_id]]" in code and "ushort iid [[instance_id]]" in code
    assert "uint _crossglPrimitiveID [[primitive_id]]" in code
    assert "ushort pid = ushort(_crossglPrimitiveID);" in code
    assert "uchar sid = uchar(_crossglSampleID);" in code
    # A colour attachment has no 8-bit type.
    assert "ushort4 a [[color(0)]];" in code and "short2 b [[color(1)]];" in code
    assert "short c [[color(2)]];" in code
    assert "o.a = ushort4(i.tag + uchar4(uchar(pid)));" in code
    assert "uchar4 tag [[user(TEXCOORD1)]] [[flat]];" in code


COMPUTE_INPUTS = """
shader Narrow {
    RWStructuredBuffer<uint> o;
    compute {
        layout(local_size_x = 4, local_size_y = 1, local_size_z = 1) in;
        void main(u16vec3 group @ gl_WorkGroupID, uint8_t lane @ gl_LocalInvocationIndex,
                  i16vec3 place @ gl_LocalInvocationID) {
            o[0] = uint(group.x) + uint(lane) + uint(place.x);
        }
    }
}
"""


def test_compute_inputs_are_ushort_or_converted(tmp_path):
    code = _metal(tmp_path, COMPUTE_INPUTS, ".cgl")
    assert "ushort3 group [[threadgroup_position_in_grid]]" in code
    assert "uchar lane = uchar(" in code and "short3 place = short3(" in code


OFFSETS = """
Texture2D<float4> t : register(t0);
SamplerState s : register(s0);
RWStructuredBuffer<float4> o : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  int16_t2 offset = int16_t2(1, id.x);
  o[0] = t.SampleLevel(s, float2(0, 0), 0, offset);
}
"""


def test_texture_offsets_are_converted_to_int(tmp_path):
    assert "level(0), int2(offset))" in _metal(tmp_path, OFFSETS, ".hlsl")


CONSTANTS = """#include <metal_stdlib>
using namespace metal;
constant short first [[function_constant(0)]];
constant uchar second [[function_constant(1)]];
kernel void k(device int* o [[buffer(0)]]) { o[0] = first * second; }
"""


def test_function_constants_keep_their_narrow_types(tmp_path):
    code = _metal(tmp_path, CONSTANTS, ".metal")
    assert "constant short first [[function_constant(0)]];" in code
    assert "constant uchar second [[function_constant(1)]];" in code
