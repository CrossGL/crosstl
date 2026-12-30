"""HLSL intrinsics that a target does not define (:mod:`crosstl.translator.semantics.hlsl_intrinsic_helpers`)."""

from __future__ import annotations

import struct

import pytest

import crosstl
from crosstl.translator.semantics.hlsl_intrinsic_helpers import (
    PREFIX,
    helper_program_source,
)
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import validators

TARGETS = "opengl vulkan metal wgsl cuda hip opencl rust mojo".split()
LANGUAGES = {"opengl": "glsl", "vulkan": "spirv"}

# Every statement stores words, so that one test compares them all.
BODY = """
RWStructuredBuffer<uint> values : register(u0);
RWStructuredBuffer<uint> words : register(u1);

uint sum4(uint4 v) { return v.x + v.y * 256 + v.z * 65536 + v.w * 16777216; }

[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint u = values[id.x];
    float x = float(u);
    words[0] = asuint(lit(x - 4, x, 2).z);
    words[1] = asuint(lit(4 - x, x, 2).z + lit(4 - x, x, 2).y);
    words[2] = asuint(lit(x, -x, 2).z + lit(x, x, 2).x + lit(x, x, 2).w);
    words[3] = asuint(dot2add(half2(x, 2), half2(3, 4), 0.5));
    uint4 m = msad4(0x01020304u, uint2(0x05060708u, 0x090a0b00u + u), uint4(1, 2, 3, 4));
    words[4] = sum4(m);
    words[5] = msad4(0x00FF0004u, uint2(u, 0), 0).x;
    words[6] = sum4(D3DCOLORtoUBYTE4(float4(1, 0.5, 0.25, x / 255)));
    words[7] = pack_u8(uint4(u, 2, 300, 255));
    words[8] = pack_s8(int4(-1, 2, -128, u));
    words[9] = pack_clamp_u8(int4(-7, 300, u, 255));
    words[10] = pack_clamp_s8(int4(-700, 300, u, -1));
    words[11] = sum4(unpack_u8u32(0x80FF0100u + u));
    int4 s = unpack_s8s32(0x80FF7F00u + u);
    words[12] = s.x + s.y * 1000 + s.z * 100000 + s.w * 1000000;
    words[13] = dot4add_u8packed(0xFF020300u + u, 0xFF0A0B0Cu, 5);
    words[14] = dot4add_i8packed(0xFF020300u + u, 0x7F0A0B80u, -5);
    words[15] = f32tof16(x) + f32tof16(float2(0, -x)).y * 65536;
    words[16] = asuint(f16tof32(0x3C00u + u));
    words[17] = asuint(f16tof32(uint2(0, u)).y);
}
"""


def word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def expected():
    signed = 7 + 127 * 1000 - 1 * 100000 - 128 * 1000000
    # The four windows of the source bytes 08 07 06 05 07 0b 0a 09, against 04 03 02 01.
    windows = [(8, 7, 6, 5), (7, 6, 5, 7), (6, 5, 7, 11), (5, 7, 11, 10)]
    sums = [
        index + 1 + sum(abs(a - b) for a, b in zip(window, (4, 3, 2, 1)))
        for index, window in enumerate(windows)
    ]
    return [
        word(49.0),
        word(0.0),
        word(2.0),
        word(29.5),
        sum(value << (8 * index) for index, value in enumerate(sums)),
        3 + 255,
        63 | 127 << 8 | 255 << 16 | 7 << 24,
        7 | 2 << 8 | 44 << 16 | 255 << 24,
        255 | 2 << 8 | 128 << 16 | 7 << 24,
        255 << 8 | 7 << 16 | 255 << 24,
        128 | 127 << 8 | 7 << 16 | 255 << 24,
        7 | 1 << 8 | 255 << 16 | 128 << 24,
        signed & 0xFFFFFFFF,
        5 + 7 * 12 + 3 * 11 + 2 * 10 + 255 * 255,
        (-5 + 7 * -128 + 3 * 11 + 2 * 10 - 127) & 0xFFFFFFFF,
        0x4700 | 0xC700 << 16,
        word(1 + 7 / 1024),
        word(7 * 2.0**-24),
    ]


def translate(tmp_path, backend, source=BODY, name="shader.hlsl"):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
def test_every_intrinsic_translates(tmp_path, backend):
    code = translate(tmp_path, backend)
    language = LANGUAGES.get(backend, backend)
    if not validators.available(language):
        pytest.skip(f"no compiler for {language} is installed")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("backend", ["directx", "slang", "cgl"])
def test_targets_that_have_the_intrinsics_keep_them(tmp_path, backend):
    code = translate(tmp_path, backend)
    assert "D3DCOLORtoUBYTE4(" in code
    if backend == "slang":
        # slangc's own msad4 also counts the bytes that the reference masks.
        assert f"{PREFIX}msad4" in code
    else:
        assert PREFIX not in code
        assert "msad4(" in code


def test_a_helper_is_added_once_and_only_when_needed(tmp_path):
    code = translate(tmp_path, "metal")
    assert code.count(f" {PREFIX}lit(float") == 1
    # Metal's as_type writes the packed byte functions.
    assert f"{PREFIX}pack" not in code


def test_a_function_of_the_program_is_not_replaced(tmp_path):
    source = """
    RWStructuredBuffer<float> values : register(u0);
    float dot2add(float a, float b) { return a - b; }
    [numthreads(1, 1, 1)]
    void main() { values[0] = dot2add(values[1], values[2]); }
    """
    code = translate(tmp_path, "opengl", source)
    assert PREFIX not in code


def test_a_call_inside_another_types_it(tmp_path):
    source = """
    RWStructuredBuffer<float2> values : register(u0);
    [numthreads(1, 1, 1)]
    void main() { values[0] = f16tof32(f32tof16(values[1])); }
    """
    code = translate(tmp_path, "opencl", source)
    assert f"{PREFIX}f16tof322({PREFIX}f32tof162(" in code


def test_a_resource_with_a_short_name_is_not_hidden(tmp_path):
    source = """
    RWStructuredBuffer<uint> v : register(u0);
    RWStructuredBuffer<uint> h : register(u1);
    [numthreads(1, 1, 1)]
    void main() { v[0] = pack_u8(uint4(1, 2, h[0], 4)) + f32tof16(h[1]); }
    """
    assert f"{PREFIX}pack_u8(" in translate(tmp_path, "opencl", source)


def assemble(tmp_path, code):
    if not validators.command("spirv-as"):
        pytest.skip("spirv-as is not installed")
    (tmp_path / "program.spvasm").write_text(code, encoding="utf-8")
    binary = tmp_path / "program.spv"
    run_tool(["spirv-as", str(tmp_path / "program.spvasm"), "-o", str(binary)])
    return binary


def test_values(tmp_path):
    binary = assemble(tmp_path, translate(tmp_path, "vulkan"))
    _, words = run_compute(tmp_path, binary, [("I", [7]), ("I", [0] * 18)])
    assert words == expected()


def half_bits(value):
    try:
        return struct.unpack("<H", struct.pack("<e", value))[0]
    except OverflowError:
        return 0x7C00 if value > 0 else 0xFC00


def test_bit_conversions_of_halves(tmp_path):
    """The helpers for CUDA, HIP, OpenCL C and Mojo, which have no ``packHalf2x16``."""
    source = f"""shader S {{
        {helper_program_source(["f16tof32", "f32tof16"], converts_bits=True)}
        compute {{
            layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
            buffer uint* inp;
            buffer uint* outp;
            void main() {{
                uint i = gl_GlobalInvocationID.x;
                outp[2 * i] = {PREFIX}f32tof16(uintBitsToFloat(inp[i]));
                outp[2 * i + 1] = floatBitsToUint({PREFIX}f16tof32(inp[i] & 65535u));
            }}
        }}
    }}"""
    binary = assemble(tmp_path, translate(tmp_path, "vulkan", source, "s.cgl"))
    floats = [0.0, -0.0, 1.0, -2.5, 65504.0, 65519.0, 65520.0, 1e9, -1e9, 0.1, 1 / 3]
    floats += [
        2.0**-14,
        2.0**-24,
        2.0**-25,
        1.5 * 2.0**-25,
        2.0**-26,
        3.1e-6,
        6.0975e-5,
    ]
    floats += [1 + 2.0**-11, 1 + 3 * 2.0**-11, 2.0**-14 - 2.0**-26]
    inputs = [word(value) for value in floats]
    inputs += [0x3C01, 0x0001, 0x83FF, 0x7BFF, 0x7C00, 0xFC00, 0x0400]
    _, words = run_compute(
        tmp_path, binary, [("I", inputs), ("I", [0] * 2 * len(inputs))]
    )
    for index, bits in enumerate(inputs):
        single = struct.unpack("<f", struct.pack("<I", bits))[0]
        assert words[2 * index] == half_bits(single), single
        half = struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]
        assert words[2 * index + 1] == word(half), hex(bits)


def test_wgsl_converts_the_operands_and_results_of_packed_dot_products(tmp_path):
    source = """
    RWStructuredBuffer<uint> words : register(u0);
    RWStructuredBuffer<int> signs : register(u1);
    [numthreads(1, 1, 1)]
    void main(uint3 id : SV_DispatchThreadID) {
        uint u = id.x;
        int k = signs[0];
        words[0] = dot4add_i8packed(u, 2u, -5);
        words[1] = dot4add_u8packed(u, k, k);
        words[2] = dot4add_i8packed(u, u, u);
        signs[1] = dot4add_u8packed(u, 2u, 5);
        signs[2] = dot4add_i8packed(u, u, k);
        words[3] = asuint(dot4add_i8packed(u, u, k) * 0.5);
    }
    """
    code = translate(tmp_path, "wgsl", source)
    assert "u32((-5 + dot4I8Packed(u, 2u)))" in code
    assert "= (u32(k) + dot4U8Packed(u, u32(k)));" in code
    assert "u32((i32(u) + dot4I8Packed(u, u)))" in code
    assert "i32((5 + dot4U8Packed(u, 2u)))" in code
    assert "= (k + dot4I8Packed(u, u));" in code
    if validators.available("wgsl"):
        verdict = validators.validate("wgsl", code, "compute")
        assert verdict.accepted, verdict.log + code
