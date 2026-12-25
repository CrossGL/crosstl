"""Remainders of 16-bit floating values in GLSL output, which are exact in binary32."""

from __future__ import annotations

import json
import math
import random
import struct
import subprocess
import sys

import pytest

import crosstl
from tools.coverage import validators

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void remainders(device const uint* pairs [[buffer(0)]], device float* results [[buffer(1)]],
                       uint i [[thread_position_in_grid]]) {
    half a = as_type<half>(ushort(pairs[i] & 0xffffu)), b = as_type<half>(ushort(pairs[i] >> 16u));
    results[4 * i] = float(fmod(a, b));
    results[4 * i + 1] = fmod(half3(a, b, -a), b).z;
    half2 swapped = metal::fmod(half2(b, a), half2(a, b));
    results[4 * i + 2] = swapped.x;
    results[4 * i + 3] = fmod(half2(a, b), 1.0).x;
}
"""
RUN = """
import json, moderngl, struct, sys
shader, words = json.load(sys.stdin)
context = moderngl.create_standalone_context(require=430, backend="egl")
context.buffer(struct.pack(f"{len(words)}I", *words)).bind_to_storage_buffer(0)
result = context.buffer(reserve=16 * len(words))
result.bind_to_storage_buffer(1)
context.compute_shader(shader).run(len(words))
print(json.dumps(struct.unpack(f"{4 * len(words)}f", result.read())))
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _half(word):
    return struct.unpack("<e", struct.pack("<H", word))[0]


def test_a_driver_computes_the_exact_remainder(tmp_path):
    generator = random.Random(16)
    # Finite, normal and subnormal values of both signs; the divisor is not zero.
    halves = [w for w in range(0x10000) if w & 0x7C00 != 0x7C00 and w & 0x7FFF]
    words = [
        generator.choice(halves) | generator.choice(halves) << 16 for _ in range(4000)
    ]
    ran = subprocess.run(
        [sys.executable, "-c", RUN],
        input=json.dumps([_translate(tmp_path, KERNEL, "opengl"), words]),
        capture_output=True,
        text=True,
    )
    if "ModuleNotFoundError" in ran.stderr or "create_standalone" in ran.stderr:
        pytest.skip("no OpenGL 4.3 context")
    assert ran.returncode == 0, ran.stderr
    results = json.loads(ran.stdout)
    for index, word in enumerate(words):
        a, b = _half(word & 0xFFFF), _half(word >> 16)
        expected = [
            math.fmod(a, b),
            math.fmod(-a, b),
            math.fmod(b, a),
            math.fmod(a, 1.0),
        ]
        assert results[4 * index : 4 * index + 4] == expected, (a, b)


@pytest.mark.parametrize("target,language", [("opengl", "glsl"), ("gles", "gles")])
def test_the_remainder_compiles(tmp_path, target, language):
    code = _translate(tmp_path, KERNEL, target)
    assert "crossgl_fmod_vec3(" in code
    if not validators.available(language):
        pytest.skip(f"no {target} compiler is installed")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log + code


def test_the_remainder_of_bfloat_values_keeps_their_format(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void main0(device float* o [[buffer(0)]]) {
    bfloat a = bfloat(o[0]), b = bfloat(o[1]);
    o[2] = float(fmod(a, b));
}
"""
    code = _translate(tmp_path, source, "opengl")
    assert "crossgl_fmod_float(a, b)" in code
