"""``x op= e`` computes in the common type of ``x`` and ``e``, and stores the result in the type of ``x``.

SPIR-V, WGSL and Slang output converted ``e`` to the type of ``x`` first, so ``x *= 1.5f`` left an ``int`` as it was.
8-bit integers in buffers did not wrap in HLSL, SPIR-V and WGSL output.
"""

from __future__ import annotations

import re
import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "vulkan",
    "wgsl": "wgsl",
    "slang": "slang",
}
KERNEL = """#include <metal_stdlib>
using namespace metal;
static float half_of(thread int& x) {{ x += 1; return 0.5f; }}
kernel void run(device int* p [[buffer(0)]], device int* out [[buffer(1)]], constant uint& two [[buffer(2)]]) {{
  uint u = two;
{cases}
}}
"""
# Statements and the value of ``r`` after them, where ``u`` is 2.
CASES = [
    ("int x = -7; x *= 1.5f; r = x;", -10),
    ("int x = -7; x /= 0.5f; r = x;", -14),
    ("int x = -7; x += 0.5f; r = x;", -6),
    ("uint x = 7; x -= 2.5f; r = x;", 4),
    ("int x = -7; x /= u; r = x;", 2147483644),
    ("int x = -7; x %= u + 3; r = x;", 4),
    ("p[0] = -7; p[0] *= 1.5f; p[0]++; r = p[0];", -9),
    ("p[0] = -7; p[0] /= u; r = p[0];", 2147483644),
    ("short x = -7; x *= 1.5f; r = x;", -10),
    ("short x = -7; x /= u; r = x;", -4),
    ("short x = 1000; x *= 100; r = x;", -31072),
    ("short x = 7; x /= 100000; r = x;", 0),
    ("int x = 7; int y = (x *= 1.5f); r = x + y;", 20),
    ("int x = 7; for (int k = 0; k < 2; k++) x *= 1.5f; r = x;", 15),
    ("int x[2] = {7, 8}; x[u - 1] *= 1.5f; r = x[1];", 12),
    ("int x[2] = {7, 8}; int j = 0; x[j++] *= 1.5f; r = x[0] * 10 + j;", 101),
    ("int x = 7; x *= half_of(x); r = x;", 4),
    ("int3 x = int3(-7); x /= int3(2, 3, 4); r = x.y;", -2),
    ("float x = 2.5f; x *= u; r = int(x);", 5),
    ("uint x = 100; x /= 3; r = x;", 33),
]
BYTE_CASES = [
    ("b[0] = 100; b[0] += 100; r = b[0];", -56),
    ("b[0] = 7; b[0] = b[0] * 30; r = b[0];", -46),
    ("b[0] = 9; b[0] <<= 4; r = b[0];", -112),
    ("b[0] = 100; int j = 0; b[j++] += 100; r = b[0] + j;", -55),
    ("v[0] = char4(100); v[0] += char4(100); r = v[0].z;", -56),
    ("v[0] = char4(100); v[0].xz += char2(100); r = v[0].z;", -56),
    ("v[0].z = u * 100; r = v[0].z;", -56),
    ("char4 c = char4(100); c.z += 100; r = c.z;", -56),
    ("char a[2] = {100, 100}; a[u - 1] += 100; a[0]++; r = a[0] + a[1];", 45),
    ("char a[2] = {127, 1}; int j = 0; a[j++]++; --a[j++]; r = a[0] + a[1] + j;", -126),
    ("b[0] = 127; int j = 0; b[j++]++; r = b[0] + j;", -127),
    (
        "half h[2] = {2, 3}; int j = 0; h[j++]++; h[j++] *= 1.5f; r = int(h[0] * h[1] * 2);",
        27,
    ),
    ("char x = 127; int y = x++; r = x * 2 + y;", -129),
    ("b[0] = 127; int y = ++b[0]; r = y;", -128),
    ("b[0] = 127; int y = b[0]++; r = b[0] * 2 + y;", -129),
]


# Values of assignments and increments whose place has an effect, or whose type the target does not have.
SEQUENCES = [
    (
        "int x[2] = {7, 8}; int j = 0; int y = u > 5 ? (x[j++] *= 1.5f) : 5; r = y * 100 + x[0] * 10 + j;",
        570,
    ),
    (
        "int x[2] = {7, 8}; int j = 0; bool c = u > 5 && (x[j++] *= 1.5f) > 2; r = (c ? 100 : 0) + x[0] * 10 + j;",
        70,
    ),
    (
        "int x[4] = {7, 8, 9, 10}; for (int j = 0; j < 3; x[j++] *= 1.5f) {} r = x[0] + x[2] * 100 + x[3] * 10000;",
        101310,
    ),
    (
        "int x[2] = {7, 8}; int j = 0; int y = u > 1 ? (x[j++] /= u) : 5; r = y * 100 + x[0] * 10 + j;",
        331,
    ),
    (
        "uint x[2] = {7, 8}; int j = 0; long w = 3; uint y = (x[j++] += w) * 2; r = y + j;",
        21,
    ),
    ("b[0] = 127; int j = 0; int y = b[j++]++; r = b[0] * 2 + y + j;", -128),
    ("b[0] = 127; int j = 0; int y = ++b[j++]; r = y + j;", -127),
    ("b[1] = 5; int j = 1; while (b[j]-- > 3) {} r = b[1];", 2),
    ("half q = 2; float y = q++ * 2; r = int(y + q);", 7),
    (
        "half h[2] = {2, 3}; int j = 0; float y = h[j++]--; r = int(y * 100 + h[0] * 10) + j;",
        211,
    ),
    (
        "half h[2] = {2, 3}; int j = 0; float y = (h[j++] *= 2.5f); r = int(y * 10) + j;",
        51,
    ),
]


def _translate(tmp_path, cases, target):
    body = "\n".join(
        f"  {{ int r; {code} out[{index}] = r; }}" for index, code in enumerate(cases)
    )
    source = KERNEL.format(cases=body)
    if any("b[" in code or "v[" in code for code in cases):
        source = source.replace(
            "constant uint& two [[buffer(2)]]",
            "constant uint& two [[buffer(2)]], device char* b [[buffer(3)]], device char4* v [[buffer(4)]]",
        )
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def _values(tmp_path, code, target, count, *more):
    language = TARGETS[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly, code
    buffers = [bytes(16), bytes(4 * count), struct.pack("<I", 2), *more]
    return struct.unpack(f"<{count}i", _run(tmp_path, env, assembly, buffers)[1])


@pytest.mark.parametrize("target", TARGETS)
def test_compound_assignments_compute_in_the_common_type(tmp_path, target):
    code = _translate(tmp_path, [code for code, _ in CASES], target)
    values = _values(tmp_path, code, target, len(CASES))
    assert dict(zip((c for c, _ in CASES), values)) == dict(CASES)


@pytest.mark.parametrize("target", TARGETS)
def test_bytes_in_memory_wrap(tmp_path, target):
    code = _translate(tmp_path, [code for code, _ in BYTE_CASES], target)
    values = _values(tmp_path, code, target, len(BYTE_CASES), bytes(16), bytes(64))
    assert dict(zip((c for c, _ in BYTE_CASES), values)) == dict(BYTE_CASES)


@pytest.mark.parametrize("target", TARGETS)
def test_operands_with_an_effect_are_computed_once_in_an_expression(tmp_path, target):
    # WGSL refuses the steps of half variables that are chosen by an expression.
    sequences = [
        (code, value)
        for code, value in SEQUENCES
        if target != "wgsl" or "half " not in code
    ]
    code = _translate(tmp_path, [code for code, _ in sequences], target)
    values = _values(tmp_path, code, target, len(sequences), bytes(16), bytes(64))
    assert dict(zip((c for c, _ in sequences), values)) == dict(sequences)


SLANG = """RWStructuredBuffer<int> p;
RWStructuredBuffer<int> result;
RWStructuredBuffer<uint> two;
[shader("compute")]
[numthreads(1, 1, 1)]
void run() {
    uint u = two[0];
    int x = -7;
    x *= 1.5f;
    result[0] = x;
    x = -7;
    x /= u;
    result[1] = x;
    int16_t y = int16_t(-7);
    y %= u + 3;
    result[2] = y;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_slang_program_keeps_slang_conversions(tmp_path, target):
    """Slang converts the right operand to the type of the left one, which is the type it computes in."""
    path = tmp_path / "kernel.slang"
    path.write_text(SLANG)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert _values(tmp_path, code, target, 4)[:3] == (-7, -3, -2)


@pytest.mark.parametrize("target", ("rust", "mojo"))
def test_an_effect_in_the_step_of_a_loop_happens_once(tmp_path, target):
    case = (
        "int x[4] = {7, 8, 9, 10}; for (int j = 0; j < 3; x[j++] *= 1.5f) {} r = x[0];"
    )
    code = _translate(tmp_path, [case], target)
    assert len(re.findall(r"\bj \+= 1\b|\bj = j \+ 1\b", code)) == 1


@pytest.mark.parametrize("target", ("cuda", "hip", "metal", "directx"))
def test_targets_with_the_same_rule_keep_the_operator(tmp_path, target):
    code = _translate(tmp_path, ["int x = -7; x *= 1.5f; x /= u; r = x;"], target)
    assert "x /= u" in code


SHORT_VECTORS = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { i16vec4 a; u16vec4 b; } data;
layout(std430, binding = 1) buffer Out { int result[4]; } outputs;
void main() {
    i16vec2 x = data.a.xy + data.a.zw + i16vec2(1);
    u16vec2 y = data.b.xy * data.b.zw + u16vec2(1);
    outputs.result[0] = int(x.x);
    outputs.result[1] = int(x.y);
    outputs.result[2] = int(y.x);
    outputs.result[3] = int(y.y);
}
"""


@pytest.mark.parametrize("target", ("directx", "slang"))
def test_vectors_of_short_integers_keep_their_width(tmp_path, target):
    """Only scalars are promoted to ``int``: a sum of 16-bit vectors is a 16-bit vector."""
    path = tmp_path / "vectors.comp"
    path.write_text(SHORT_VECTORS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    shorts = struct.pack("<4h4H", 100, 200, 32667, 5, 3, 300, 7, 300)
    language = TARGETS[target]
    env = _vulkan_runtime()
    if env is None or not lowering.can_lower(language) or not shutil.which("spirv-as"):
        pytest.skip("requires the compiler, spirv-as and a Vulkan driver")
    assembly = execution.as_spirv(language, code)
    assert assembly, code
    output = _run(tmp_path, env, assembly, [shorts, bytes(16)])[1]
    assert struct.unpack("<4i", output) == (-32768, 206, 22, 300 * 300 % 65536 + 1)


@pytest.mark.parametrize("target", ("opengl", "vulkan"))
def test_a_place_behind_an_address_is_converted(tmp_path, target):
    """Reading an address as a reference has no effect, so the place may be written twice."""
    path = tmp_path / "address.hlsl"
    path.write_text(
        "[[vk::binding(0)]] StructuredBuffer<uint64_t> at;\ntypedef vk::BufferPointer<float> F;\n"
        "[numthreads(1, 1, 1)] void main() { F f = F(at[1] + 4); f.Get() += 2; }\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if lowering.can_lower(TARGETS[target]):
        assert execution.as_spirv(TARGETS[target], code), code
