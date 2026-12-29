"""Bit casts between vectors of other lane widths: ``as_type<uchar4>(word)`` and its forms in WGSL, Slang and HLSL.

Each kernel casts values of all types of one size to all the others, and its results are compared with Python's
``struct`` module, which reads the same little-endian bytes.
"""

import struct

import pytest

import crosstl
from crosstl.translator.semantics.lane_bit_casts import BitCastSizeError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# Metal's scalar types: the format of a value in ``struct`` and its bytes.
SCALARS = {
    "char": ("b", 1),
    "uchar": ("B", 1),
    "short": ("h", 2),
    "ushort": ("H", 2),
    "half": ("e", 2),
    "int": ("i", 4),
    "uint": ("I", 4),
    "float": ("f", 4),
    "long": ("q", 8),
    "ulong": ("Q", 8),
}
# Bytes of a size with lanes of either sign that are finite numbers as halves and as floats.
VALUES = {
    1: (b"\x85", b"\x7f"),
    2: (b"\x85\xc1", b"\x7f\x3c"),
    3: (b"\x85\x01\xfe", b"\x7f\x80\x3c"),
    4: (b"\x85\x21\x7f\xc2", b"\xfe\xbf\x01\x42"),
    6: (b"\x85\x21\x7f\xc2\x01\x3c", b"\xfe\xbf\x01\x42\x80\x80"),
    8: (b"\x85\x21\x7f\xc2\xfe\xbf\x01\x42", b"\x00\x3c\x85\xc1\x99\xee\x10\x40"),
    16: (
        b"\x85\x21\x7f\xc2\xfe\xbf\x01\x42\x00\x3c\x85\xc1\x99\xee\x10\x40",
        b"\x01\x3c\x99\x40\x85\x21\x7f\xc2\x99\xee\x10\xc0\xfe\xbf\x01\x42",
    ),
}
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def types_of(size):
    """The name, scalar name, ``struct`` format and lanes of every type of ``size`` bytes."""
    return [
        (name if lanes == 1 else f"{name}{lanes}", name, code, lanes)
        for name, (code, width) in SCALARS.items()
        for lanes in (1, 2, 3, 4)
        if width * lanes == size
    ]


def lane_words(name, value):
    """The words that :func:`stores` writes for a lane."""
    if name in ("long", "ulong"):
        return [value & 0xFFFFFFFF, (value >> 32) & 0xFFFFFFFF]
    if name in ("half", "float"):
        return list(struct.unpack("<I", struct.pack("<f", value)))
    return [value & 0xFFFFFFFF]


def stores(name, text):
    if name in ("long", "ulong"):
        return f"o[k++] = uint(ulong({text})); o[k++] = uint(ulong({text}) >> 32); "
    if name in ("half", "float"):
        return f"o[k++] = as_type<uint>(float({text})); "
    if name in ("char", "short", "int"):
        return f"o[k++] = uint(int({text})); "
    return f"o[k++] = uint({text}); "


def lanes_of(text, lanes):
    return [text] if lanes == 1 else [f"{text}.{lane}" for lane in "xyzw"[:lanes]]


def cast_kernel(size):
    """A kernel of the casts between all types of ``size`` bytes, its input words and the words it leaves."""
    body, words, expected = [], [], []
    for data in VALUES[size]:
        for source, scalar, code, lanes in types_of(size):
            parts = []
            width = SCALARS[scalar][1]
            unsigned = struct.unpack(
                f"<{lanes}{ {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}[width]}", data
            )
            for value in unsigned:
                word = f"s[{len(words)}]"
                words.append(value & 0xFFFFFFFF)
                if width == 8:
                    parts.append(
                        f"{scalar}(ulong({word}) | (ulong(s[{len(words)}]) << 32))"
                    )
                    words.append(value >> 32)
                elif scalar == "half":
                    parts.append(f"as_type<half>(ushort({word}))")
                elif scalar == "float":
                    parts.append(f"as_type<float>({word})")
                else:
                    parts.append(f"{scalar}({word})")
            made = parts[0] if lanes == 1 else f"{source}({', '.join(parts)})"
            body.append(f"{{ {source} x = {made};")
            for result, name, form, count in types_of(size):
                body.append(f"  {{ {result} y = as_type<{result}>(x);")
                body.extend(stores(name, lane) for lane in lanes_of("y", count))
                body.append("  }")
                values = struct.unpack(f"<{count}{form}", data)
                if count == 1:
                    # A cast that is an operand has no variable whose type gives it a sign.
                    body.append(stores(name, f"as_type<{result}>(x)"))
                    values *= 2
                for value in values:
                    expected += lane_words(name, value)
            body.append("}")
    lines = "\n".join(body)
    source = (
        f"{HEADER}kernel void k(device const uint* s [[buffer(0)]], device uint* o [[buffer(1)]]) {{\n"
        f"uint k = 0;\n{lines}\n}}\n"
    )
    return source, words, expected


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("size", VALUES)
def test_a_cast_keeps_the_bits_of_every_type(tmp_path, size, target):
    source, words, expected = cast_kernel(size)
    buffers = [("I", words), ("I", [0] * len(expected))]

    assert kernel_values(tmp_path, source, target, buffers, 1)[1] == expected


def translate(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def one_cast(source, result):
    return (
        f"{HEADER}kernel void k(device const uint* s [[buffer(0)]], device float* o [[buffer(1)]],\n"
        f"    uint i [[thread_position_in_grid]]) {{\n"
        f"  {source} x = {source}(s[i]);\n  {result} y = as_type<{result}>(x);\n  o[i] = float(y{'.y' if result[-1] in '234' else ''});\n}}\n"
    )


def test_opencl_casts_with_its_own_functions(tmp_path):
    assert "uchar4 y = as_uchar4(x);" in translate(
        tmp_path, one_cast("uint", "uchar4"), "opencl"
    )
    assert "uint y = as_uint(x);" in translate(
        tmp_path, one_cast("half2", "uint"), "opencl"
    )
    assert "long2 y = as_long2(x);" in translate(
        tmp_path, one_cast("int4", "long2"), "opencl"
    )


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo"])
@pytest.mark.parametrize(
    "source, result",
    [("uint", "half2"), ("char4", "uint"), ("short3", "half3")],
)
def test_targets_without_the_cast_call_a_helper(tmp_path, target, source, result):
    code = translate(tmp_path, one_cast(source, result), target)

    assert "as_type" not in code
    assert code.count("cgl_rule_bits_") == 2


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_casts_scalars_with_its_own_functions(tmp_path, target):
    written = {
        ("char", "uchar"): "static_cast<unsigned char>(x)",
        ("short", "ushort"): "static_cast<unsigned short>(x)",
        ("half", "short"): "__half_as_short(x)",
        ("ushort", "half"): "__ushort_as_half(x)",
    }
    for (source, result), expected in written.items():
        assert expected in translate(tmp_path, one_cast(source, result), target)


def test_integers_of_one_width_are_converted(tmp_path):
    code = translate(tmp_path, one_cast("char", "uchar"), "wgsl")

    assert "as_type" not in code and "cgl_rule_bits_" not in code


@pytest.mark.parametrize("target", ["wgsl", "slang", "mojo", "vulkan"])
def test_a_cast_between_different_sizes_is_refused(tmp_path, target):
    with pytest.raises(
        BitCastSizeError, match=r"uint16_t \(16 bits\) to uint \(32 bits\)"
    ):
        translate(tmp_path, one_cast("ushort", "uint"), target)


# The same casts as other languages write them: two halves h of the word s[0], and the word of h + 1.
WGSL_CASTS = """enable f16;
@group(0) @binding(0) var<storage, read> s: array<u32>;
@group(0) @binding(1) var<storage, read_write> o: array<f32>;
@compute @workgroup_size(1) fn main() {
  let h = bitcast<vec2<f16>>(s[0]);
  let w = bitcast<u32>(h + vec2<f16>(1.0h, 1.0h));
  let q = bitcast<vec4<f16>>(vec2<u32>(w, s[0]));
  o[0] = f32(h.x); o[1] = f32(h.y); o[2] = f32(w & 65535u); o[3] = f32(q.y); o[4] = f32(q.z);
}
"""
SLANG_CASTS = """StructuredBuffer<uint> s; RWStructuredBuffer<float> o;
[shader("compute")] [numthreads(1, 1, 1)] void main() {
  half2 h = bit_cast<half2>(s[0]);
  uint w = bit_cast<uint>(h + half2(1.0h, 1.0h));
  half4 q = bit_cast<half4>(uint2(w, s[0]));
  o[0] = float(h.x); o[1] = float(h.y); o[2] = float(w & 65535u); o[3] = float(q.y); o[4] = float(q.z);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, suffix", [(WGSL_CASTS, ".wgsl"), (SLANG_CASTS, ".slang")]
)
def test_the_casts_of_wgsl_and_slang(tmp_path, source, suffix, target):
    (word,) = struct.unpack("<I", struct.pack("<2e", 1.5, -3.0))
    buffers = [("I", [word]), ("f", [0.0] * 5)]

    # 2.5 is 0x4100 as a half.
    assert kernel_values(tmp_path, source, target, buffers, 1, suffix)[1] == [
        1.5,
        -3.0,
        0x4100,
        -2.0,
        1.5,
    ]


def test_wgsl_refuses_a_cast_between_different_sizes(tmp_path):
    source = WGSL_CASTS.replace(
        "bitcast<vec4<f16>>(vec2<u32>(w, s[0]))", "bitcast<vec4<f16>>(w)"
    )
    with pytest.raises(ValueError, match="different sizes"):
        translate(tmp_path, source, "directx", ".wgsl")


def test_hlsl_casts_of_16_bit_lanes_reach_metal(tmp_path):
    source = """StructuredBuffer<uint> s; RWStructuredBuffer<float> o;
[numthreads(1, 1, 1)] void main() {
  half2 h = asfloat16(uint16_t2(s[0] & 65535u, s[0] >> 16));
  int16_t2 j = asint16(h);
  o[0] = float(h.x) + float(j.y);
}
"""
    code = translate(tmp_path, source, "metal", ".hlsl")

    assert "as_type<half2>(" in code and "as_type<short2>(h)" in code


HALF_BUFFERS = {
    ".metal": (
        """#include <metal_stdlib>
using namespace metal;
kernel void k(device const half* a [[buffer(0)]], device ushort* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  o[i] = as_type<ushort>(a[i]);
}
"""
    ),
    ".cl": (
        """#pragma OPENCL EXTENSION cl_khr_fp16 : enable
kernel void k(global const half* a, global ushort* o) {
  size_t i = get_global_id(0);
  o[i] = as_ushort(a[i]);
}
"""
    ),
}


@pytest.mark.parametrize("target", ["vulkan", "wgsl"])
@pytest.mark.parametrize("suffix", HALF_BUFFERS)
def test_the_bits_of_a_half_in_a_buffer_are_those_of_a_half(tmp_path, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(HALF_BUFFERS[suffix])

    code = crosstl.translate(str(path), backend=target, format_output=False)

    # The element is loaded as a float, so its bits are converted, with 0x7F800000 for infinity.
    assert "2139095040" in code
    assert "as_type" not in code


def test_slang_keeps_its_own_casts_of_16_bit_lanes(tmp_path):
    path = tmp_path / "kernel.hlsl"
    path.write_text("""StructuredBuffer<float16_t2> a : register(t0);
RWStructuredBuffer<int> o : register(u0);
[numthreads(1, 1, 1)] void main(uint3 id : SV_DispatchThreadID) {
  int16_t2 bits = asint16(a[id.x]);
  o[id.x] = bits.x + bits.y;
}
""")

    code = crosstl.translate(str(path), backend="slang", format_output=False)

    assert "asint16(a[id.x])" in code.replace("id_dispatchThreadID", "id")
