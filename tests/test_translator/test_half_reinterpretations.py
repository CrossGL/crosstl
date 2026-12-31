"""A bit cast preserves every binary16 encoding, even when the target uses float registers."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code

CUDA = """
extern "C" __global__ void read_bits(const unsigned int* src, unsigned int* dst) {
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    __half lo = __ushort_as_half((unsigned short)src[i]);
    __half hi = __short_as_half((short)(src[i] >> 16));
    dst[2u*i+1u] = (unsigned int)__half_as_ushort(lo);
    dst[2u*i+2u] = (unsigned int)((int)__half_as_short(hi));
}
"""
HEADER = """#version 450
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer InputWords { uint src[]; };
layout(std430, binding = 1) buffer OutputWords { uint dst[]; };
"""
GLSL = HEADER + """
f16vec2 observe(inout uint count, f16vec2 value) { count += 1u; return value; }
void main() {
    uint i = gl_GlobalInvocationID.x;
    uint count = 0u;
    f16vec2 pair = unpackFloat2x16(src[i]);
    u16vec2 bits = halfBitsToUint16(observe(count, pair));
    i16vec2 signed_bits = float16BitsToInt16(pair);
    dst[5u*i+1u] = packFloat2x16(uint16BitsToFloat16(bits));
    dst[5u*i+2u] = packFloat2x16(int16BitsToHalf(signed_bits));
    dst[5u*i+3u] = uint(bits.x);
    dst[5u*i+4u] = uint(int(signed_bits.y));
    dst[5u*i+5u] = count;
}
"""
INCLUDES = {
    ".cu": "#include <cuda_fp16.h>\n",
    ".hip": "#include <hip/hip_runtime.h>\n#include <hip/hip_fp16.h>\n",
}
SOURCES = {suffix: include + CUDA for suffix, include in INCLUDES.items()}
SOURCES[".comp"] = GLSL
TARGETS = ("vulkan", "wgsl", "opengl", "directx", "slang")


def translate(tmp_path, target, suffix):
    path = tmp_path / ("bits" + suffix)
    path.write_text(SOURCES[suffix], encoding="utf-8")
    options = {} if suffix == ".comp" else {"threadgroup_size": (64, 1, 1)}
    return crosstl.translate(
        str(path), backend=target, format_output=False, source_options=options
    )


@pytest.mark.parametrize("target", (*TARGETS, "metal"))
@pytest.mark.parametrize("suffix", SOURCES)
def test_bit_casts_do_not_pack_numeric_values(tmp_path, target, suffix):
    code = translate(tmp_path, target, suffix)
    assert "packhalf2x16" not in code.lower()
    assert "pack2x16float" not in code.lower()
    if target == "metal":
        assert "as_type<ushort>" in code and "as_type<half>" in code
    if target == "directx":
        assert "asuint16(" in code and "asfloat16(" in code


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", SOURCES)
def test_half_bit_patterns_and_signed_extension(tmp_path, target, suffix):
    code = translate(tmp_path, target, suffix)
    # The two lanes visit every encoding in opposite order. A repeated
    # evaluation of the vector argument would increment count twice.
    words = [low | ((65535 - low) << 16) for low in range(65536)]
    guard = 0xDECAFBAD
    expected = [guard]
    for word in words:
        low, high = struct.unpack("<Hh", struct.pack("<I", word))
        if suffix == ".comp":
            expected.extend((word, word, low, high & 0xFFFFFFFF, 1))
        else:
            expected.extend((low, high & 0xFFFFFFFF))
    expected.append(guard)
    buffers = [("I", words), ("I", [guard] * len(expected))]
    inputs, output = run_code(
        tmp_path, VALUE_TARGETS[target], code, buffers, len(words) // 64
    )
    assert inputs == words
    assert output == expected


@pytest.mark.parametrize("target", TARGETS)
def test_half_casts_in_global_initializers_and_a_user_function(tmp_path, target):
    source = HEADER.replace("local_size_x = 64", "local_size_x = 1") + """
float16_t sample_value = uint16BitsToHalf(uint16_t(0x7c91u));
f16vec2 sample_pair = unpackFloat2x16(0xfe917c91u);
uint16_t halfBitsToUint16(float16_t v) { return uint16_t(0xabcdu); }
void main() {
    dst[0] = uint(float16BitsToUint16(sample_value));
    dst[1] = packFloat2x16(sample_pair);
    dst[2] = uint(halfBitsToUint16(float16_t(src[0])));
}
"""
    path = tmp_path / "globals.comp"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    inputs, output = run_code(
        tmp_path, VALUE_TARGETS[target], code, [("I", [1]), ("I", [0] * 3)], 1
    )
    assert inputs == [1]
    assert output == [0x7C91, 0xFE917C91, 0xABCD]


@pytest.mark.parametrize("target", TARGETS)
def test_shader_constants_can_depend_on_the_same_half_cast(tmp_path, target):
    path = tmp_path / "constants.cgl"
    path.write_text(
        """shader Bits {
            const float16_t first = uint16BitsToHalf(uint16_t(0x7c91u));
            const float16_t second = uint16BitsToHalf(uint16_t(0xfe91u));
            const f16vec2 pair = unpackFloat2x16(0xfe917c91u);
            buffer uint* dst;
            compute {
                layout(local_size_x = 1) in;
                void main() {
                    dst[0] = uint(halfBitsToUint16(first));
                    dst[1] = uint(halfBitsToUint16(second));
                    dst[2] = packFloat2x16(pair);
                }
            }
        }""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    (output,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("I", [0] * 3)], 1)
    assert output == [0x7C91, 0xFE91, 0xFE917C91]


@pytest.mark.parametrize("target", ["directx", "opengl", "slang"])
@pytest.mark.parametrize("suffix", INCLUDES)
def test_numeric_rounding_precedes_the_half_bit_cast(tmp_path, target, suffix):
    source = INCLUDES[suffix] + """
extern "C" __global__ void round_then_read(const unsigned int* src, unsigned int* dst) {
    unsigned int i = blockDim.x * blockIdx.x + threadIdx.x;
    __half h = __float2half_rn(__uint_as_float(src[i]));
    dst[i] = (unsigned int)__half_as_ushort(h);
}
"""
    # Signed zeros, subnormal and normal boundaries, ties in both
    # directions near one, and finite values on either side of overflow.
    cases = [
        (0, 0),
        (0x80000000, 0x8000),
        (0x33000000, 0),
        (0x33000001, 1),
        (0xB3000001, 0x8001),
        (0x387FDFFF, 0x03FF),
        (0x387FE000, 0x0400),
        (0x3F801000, 0x3C00),
        (0x3F801001, 0x3C01),
        (0x3F803000, 0x3C02),
        (0x477FEFFF, 0x7BFF),
        (0x477FF000, 0x7C00),
        (0x7F800000, 0x7C00),
        (0xFF800000, 0xFC00),
    ]
    words, expected = map(list, zip(*cases))
    inputs, output = kernel_values(
        tmp_path,
        source,
        target,
        [("I", words), ("I", [0xDECAFBAD] * len(words))],
        len(words),
        suffix=suffix,
        source_options={"threadgroup_size": (1, 1, 1)},
    )
    assert inputs == words
    assert output == expected
