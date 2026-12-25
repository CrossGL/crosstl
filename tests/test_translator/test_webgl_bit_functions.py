"""WebGL 2 output writes the GLSL ES 3.10 bit, packing and exponent functions as helpers."""

import json
import os
import re
import subprocess
import sys

import pytest

import crosstl
from tests.conformance import runtimes
from tools.coverage import validators

GLSL = """#version 450
layout(location = 0) flat in uvec4 u;
layout(location = 1) flat in ivec4 k;
layout(location = 2) in vec4 c;
layout(location = 0) out vec4 colour;
void main() {
    uvec2 carry, borrow, high, low;
    uvec2 s = uaddCarry(u.xy, u.zw, carry) + usubBorrow(u.xy, u.zw, borrow);
    umulExtended(u.xy, u.zw, high, low);
    int msb, lsb;
    imulExtended(k.x, k.y, msb, lsb);
    ivec4 x = bitfieldExtract(k, 3, 5) + bitfieldInsert(k, k.yxwz, 2, 7);
    x += findMSB(k) + findLSB(k) + bitCount(k) + bitfieldReverse(k);
    x.x += findMSB(u.x) + findLSB(u.x) + bitCount(u.x);
    s.x += bitfieldExtract(u.x, 0, 32) + bitfieldInsert(u.x, u.y, 4, 8) + bitfieldReverse(u.z);
    uint p = packUnorm4x8(c) ^ packSnorm4x8(c);
    int e;
    float m = frexp(c.x, e);
    colour = vec4(s + carry + borrow + high + low, msb, lsb) + vec4(x);
    colour += unpackUnorm4x8(p) + unpackSnorm4x8(p) + ldexp(m, e);
}
"""
HLSL = """
float4 main(nointerpolation uint3 u : U, nointerpolation int3 k : K, float4 c : C) : SV_Target {
    uint3 a = countbits(u) + reversebits(u) + firstbithigh(u) + firstbitlow(u);
    float2 e;
    float2 m = frexp(c.xy, e);
    return a.xyzz + countbits(k).xyzz + float4(e, m) + ldexp(c, 3);
}
"""
# Operands on both sides of every branch of the helpers.
WORDS = (0, 1, 2, 3, 0xFF, 0x8000, 0xFFFF, 0x10000, 0xFFFFFF, 0x1000001)
WORDS += (0x7FFFFFFF, 0x80000000, 0x80000001, 0xFFFFFFFE, 0xFFFFFFFF, 0x3F800000)
WORDS += (0xBF19999A, 0x12345678, 0x9ABCDEF0, 0x42F6E979, 0xC2F6E979, 0x33800000)
# Each native function next to its helper; ``x``, ``y`` are words and ``o``, ``n`` a bit field.
CHECKS = {
    "bitCount_u": "uint(bitCount(x)), uint(H(x))",
    "bitCount_i": "uint(bitCount(int(x))), uint(H(int(x)))",
    "bitfieldReverse_u": "bitfieldReverse(x), H(x)",
    "findMSB_u": "uint(findMSB(x)), uint(H(x))",
    "findMSB_i": "uint(findMSB(int(x))), uint(H(int(x)))",
    "findLSB_u": "uint(findLSB(x)), uint(H(x))",
    "findLSB_i": "uint(findLSB(int(x))), uint(H(int(x)))",
    "bitfieldExtract_u": "bitfieldExtract(x, o, n), H(x, o, n)",
    "bitfieldExtract_i": "uint(bitfieldExtract(int(x), o, n)), uint(H(int(x), o, n))",
    "bitfieldInsert_u": "bitfieldInsert(x, y, o, n), H(x, y, o, n)",
    "uaddCarry": "uaddCarry(x, y, a) ^ (a << 7), H(x, y, b) ^ (b << 7)",
    "usubBorrow": "usubBorrow(x, y, a) ^ (a << 7), H(x, y, b) ^ (b << 7)",
    "packUnorm4x8": "packUnorm4x8(v), H(v)",
    "packSnorm4x8": "packSnorm4x8(v), H(v)",
    "unpackUnorm4x8": "packUnorm4x8(unpackUnorm4x8(x)), packUnorm4x8(H(x))",
    "unpackSnorm4x8": "packSnorm4x8(unpackSnorm4x8(x)), packSnorm4x8(H(x))",
    "ldexp": "floatBitsToUint(ldexp(f, o - n)), floatBitsToUint(H(f, o - n))",
    "frexp": "fraction(f), helper_fraction(f)",
    "umulExtended": "wide(x, y), helper_wide(x, y)",
    "imulExtended": "signed_wide(x, y), helper_signed_wide(x, y)",
}
RUN = """
import json, moderngl, struct, sys
shader, words = json.load(sys.stdin)
context = moderngl.create_standalone_context(require=430, backend="egl")
source = context.buffer(struct.pack(f"{len(words)}I", *words))
result = context.buffer(reserve=8 * 4096)
source.bind_to_storage_buffer(0)
result.bind_to_storage_buffer(1)
result.clear()
context.compute_shader(shader).run(1)
print(json.dumps(struct.unpack("8192I", result.read())))
"""


def translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="webgl", format_output=False)


@pytest.mark.parametrize(
    ("name", "source"), [("shader.frag", GLSL), ("shader.hlsl", HLSL)]
)
def test_the_functions_become_helpers(tmp_path, name, source):
    generated = translate(tmp_path, name, source)
    assert not re.search(r"\b(bitCount|findMSB|frexp|ldexp|packUnorm4x8)\(", generated)
    if validators.available("webgl"):
        verdict = validators.validate("webgl", generated, "fragment")
        assert verdict.accepted, verdict.log


def test_other_targets_keep_the_functions(tmp_path):
    path = tmp_path / "shader.frag"
    path.write_text(GLSL)
    generated = crosstl.translate(str(path), backend="gles", format_output=False)
    assert "cgl_es300_" not in generated
    assert "bitCount(" in generated


def test_a_function_of_the_program_keeps_its_name(tmp_path):
    source = (
        "shader s { int bitCount(uint value) { return int(value) + 1; }\n"
        "fragment { vec4 main(uint u @ U @ flat) @ gl_FragColor {\n"
        "return vec4(float(bitCount(u))); } } }\n"
    )
    assert "cgl_es300_" not in translate(tmp_path, "shader.cgl", source)


@pytest.fixture(scope="module")
def helpers(tmp_path_factory):
    text = translate(tmp_path_factory.mktemp("webgl"), "shader.frag", GLSL)
    return re.findall(r"^\w+ cgl_es300_\w+\(.*?^}$", text, re.MULTILINE | re.DOTALL)


@pytest.mark.parametrize("name", CHECKS)
def test_helpers_compute_what_the_functions_do(helpers, name):
    provision = runtimes.provision("opengl-llvmpipe")
    if not provision.available or provision.container:
        pytest.skip(provision.reason or "needs a host OpenGL")
    pairs = CHECKS[name].replace("H(", f"cgl_es300_{name}(")
    shader = (
        "#version 430\nlayout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer Words { uint words[]; };\n"
        "layout(std430, binding = 1) buffer Results { uvec2 results[]; };\n"
        + "\n".join(helpers)
        + """
uint fraction(float f) { int e; float m = frexp(f, e); return floatBitsToUint(m) ^ uint(e); }
uint helper_fraction(float f) { int e; float m = cgl_es300_frexp(f, e); return floatBitsToUint(m) ^ uint(e); }
uint wide(uint x, uint y) { uint h, l; umulExtended(x, y, h, l); return h ^ (l * 3u); }
uint helper_wide(uint x, uint y) { uint h, l; cgl_es300_umulExtended(x, y, h, l); return h ^ (l * 3u); }
uint signed_wide(uint x, uint y) { int h, l; imulExtended(int(x), int(y), h, l); return uint(h) ^ (uint(l) * 3u); }
uint helper_signed_wide(uint x, uint y) {
    int h, l;
    cgl_es300_imulExtended(int(x), int(y), h, l);
    return uint(h) ^ (uint(l) * 3u);
}
void main() {
    int count = words.length();
    for (int i = 0; i < count; ++i) {
        for (int j = 0; j < count; ++j) {
            uint x = words[i], y = words[j], a = 0u, b = 0u;
            int o = j, n = min(i, 32 - j);
            float f = uintBitsToFloat(x);
            if (isnan(f) || isinf(f) || abs(f) < 1e-30) { f = float(i) * 0.37; }
            vec4 v = vec4(int(x) >> 24, int(y), i, -j) / vec4(100.0, 2e9, 9.0, 20.0);
            results[i * count + j] = uvec2(PAIR);
        }
    }
}
""".replace("PAIR", pairs)
    )
    done = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([shader, WORDS]),
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **dict(provision.env)},
    )
    assert done.returncode == 0, done.stderr
    values = json.loads(done.stdout)[: 2 * len(WORDS) ** 2]
    differing = [i for i in range(0, len(values), 2) if values[i] != values[i + 1]]
    assert not differing, [
        (divmod(i // 2, len(WORDS)), hex(values[i]), hex(values[i + 1]))
        for i in differing[:5]
    ]
    assert any(values)
