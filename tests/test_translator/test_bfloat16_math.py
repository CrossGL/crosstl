"""Math functions of bfloat16 operands compute in binary32 and round the result once."""

import math
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("directx", "opengl", "vulkan", "wgsl", "slang")
# What Metal computes for the operands x, y and z.
FUNCTIONS = {
    "sign(x)": lambda x, y, z: math.copysign(1.0, x),
    "clamp(x, y, z)": lambda x, y, z: min(max(x, y), z),
    "copysign(x, y)": lambda x, y, z: math.copysign(x, y),
    "fdim(x, y)": lambda x, y, z: max(x - y, 0.0),
    "fmax(x, y)": lambda x, y, z: max(x, y),
    "fmin(x, y)": lambda x, y, z: min(x, y),
    "fract(z)": lambda x, y, z: z - math.floor(z),
    "mad(x, y, z)": lambda x, y, z: x * y + z,
    "mix(x, y, z)": lambda x, y, z: x + (y - x) * z,
    "rint(z)": lambda x, y, z: float(round(z)),
    "saturate(z)": lambda x, y, z: min(max(z, 0.0), 1.0),
    "select(x, y, x < z)": lambda x, y, z: y if x < z else x,
    "step(x, y)": lambda x, y, z: float(y >= x),
}
CROSSGL_FUNCTIONS = "sign clamp max min fract mix saturate step mad".split()
OPERANDS = [(3.0, -2.5, 0.75), (-1.25, 6.0, 2.5), (100.0, 7.0, 41.5)]
SOURCE = """
#include <metal_stdlib>
using namespace metal;
kernel void f(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    bfloat x = bfloat(in[3 * i]), y = bfloat(in[3 * i + 1]), z = bfloat(in[3 * i + 2]);
    WRITES
}
"""
VECTORS = """
shader vectors {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(StructuredBuffer<float> values @buffer(0), RWStructuredBuffer<float> out_ @buffer(1),
                  uvec3 at @gl_GlobalInvocationID) {
            uint i = at.x;
            bfloat16vec3 x = bfloat16vec3(bfloat16(buffer_load(values, 3 * i)));
            bfloat16vec3 y = bfloat16vec3(bfloat16(buffer_load(values, 3 * i + 1)));
            bfloat16vec3 z = bfloat16vec3(bfloat16(buffer_load(values, 3 * i + 2)));
            WRITES
        }
    }
}
"""


def bfloat(value):
    """``value`` rounded to the nearest bfloat16, ties to even."""
    bits = struct.unpack("<I", struct.pack("<f", value))[0]
    bits = (bits + 0x7FFF + (bits >> 16 & 1)) >> 16 << 16
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def check(tmp_path, target, source, expressions, suffix):
    buffers = [
        ("f", [value for operands in OPERANDS for value in operands]),
        ("f", [9.0] * len(OPERANDS) * len(expressions)),
    ]
    _in, out = kernel_values(
        tmp_path, source, target, buffers, len(OPERANDS), suffix=suffix
    )
    expected = [
        bfloat(FUNCTIONS[text](*map(bfloat, operands)))
        for operands in OPERANDS
        for text in expressions
    ]
    assert out == pytest.approx(expected, rel=2**-8)


@pytest.mark.parametrize("target", TARGETS)
def test_math_of_bfloat16_operands(tmp_path, target):
    writes = "\n    ".join(
        f"out[{len(FUNCTIONS)} * i + {index}] = float({text});"
        for index, text in enumerate(FUNCTIONS)
    )
    source = SOURCE.replace("WRITES", writes)
    check(tmp_path, target, source, list(FUNCTIONS), ".metal")


@pytest.mark.parametrize("target", TARGETS)
def test_math_of_bfloat16_vectors(tmp_path, target):
    expressions = [
        text for text in FUNCTIONS if text.split("(")[0] in CROSSGL_FUNCTIONS
    ]
    writes = "\n            ".join(
        f"bfloat16vec3 r{index} = {text}; "
        f"buffer_store(out_, {len(expressions)} * i + {index}, float(r{index}.z));"
        for index, text in enumerate(expressions)
    )
    source = VECTORS.replace("WRITES", writes)
    check(tmp_path, target, source, expressions, ".cgl")


@pytest.mark.parametrize("target", TARGETS)
def test_the_next_bfloat16_is_not_the_next_float(tmp_path, target):
    source = tmp_path / "source.metal"
    source.write_text(SOURCE.replace("WRITES", "out[i] = float(nextafter(x, y)) + z;"))
    with pytest.raises(Exception, match="nextafter"):
        crosstl.translate(str(source), backend=target)
