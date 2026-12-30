"""Metal casts to a reference, and local variables that a function writes as another type."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
struct Lanes { float2 v; };
struct Mixed { float a; uint b; };
void doubled(thread uint& bits) { bits += 1u << 23; }
void both(thread uint* bits) { for (int i = 0; i < 2; i++) bits[i] += 1u << 23; }
void exponent(thread uint* words) { words[1] = words[0] >> 23; }
uint last(thread uchar* bytes, float x) { bytes[3] = 0x40; bytes[2] = 0; return uint(x); }
uint read(const thread uint& bits) { return bits >> 23; }
template <typename T, typename U> T bits_as(U x) { return reinterpret_cast<thread T&>(x); }

kernel void casts(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float x = in[0];
    float2 v = float2(in[0], in[1]);
    BODY
}
"""
CASES = {
    "read": (
        "out[0] = reinterpret_cast<thread uint&>(x) >> 23; const thread uint& u = (const thread uint&)v.y; "
        "out[1] = u >> 23; out[2] = bits_as<float>(0x40000000u); out[3] = read(reinterpret_cast<thread uint&>(x));",
        [127, 128, 2, 127],
    ),
    "write": (
        "reinterpret_cast<thread uint&>(x) = 0x40000000u; ((thread uint&)x) += 1u << 23; out[0] = x; "
        "thread uint& u = reinterpret_cast<thread uint&>(x); u -= 1u << 24; out[1] = x;",
        [4, 1],
    ),
    "structures": (
        "Pair p = {x, 2}; thread Lanes& lanes = reinterpret_cast<thread Lanes&>(p); lanes.v.y = 5; out[0] = p.b; "
        "float4 f = float4(1, 2, 3, 4); reinterpret_cast<thread float2x2&>(f)[1][0] = 9; out[1] = f.z;",
        [5, 9],
    ),
    "buffers": (
        "device uint& u = reinterpret_cast<device uint&>(out[1]); u = 0x40000000u; out[0] = out[1]; "
        "reinterpret_cast<device uint&>(out[2]) = 0x3f800000u;",
        [2, 2, 1],
    ),
    "arguments": (
        "doubled(reinterpret_cast<thread uint&>(x)); out[0] = x; float many[2] = {1, 1}; int i = int(in[0]); "
        "doubled(reinterpret_cast<thread uint&>(many[i])); out[1] = many[1]; out[2] = many[0];",
        [2, 2, 1],
    ),
    "pointers": (
        "both(reinterpret_cast<thread uint*>(&v)); out[0] = v.x; out[1] = v.y; "
        "Mixed mixed = {x, 2}; exponent((thread uint*)&mixed); out[2] = mixed.b; "
        "uint r = last((thread uchar*)&x, x); out[3] = x + r;",
        [2, 4, 127, 3],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_casts_name_the_same_memory(tmp_path, target, case):
    body, wanted = CASES[case]
    buffers = [("f", [0.0] * 4), ("f", [1.0, 2.0])]
    source = SOURCE.replace("BODY", body)
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[: len(wanted)] == wanted
