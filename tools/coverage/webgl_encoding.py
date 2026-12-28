"""WebGL bit and packing operations with exact 32-bit transport."""

import struct

# JSON cannot convey non-finite floats or preserve the sign of every zero.
# The browser uses unsigned views of Float32Array for these transfers.
WORD_INPUTS = {"isinf", "isnan", "floatBitsToInt", "floatBitsToUint"}
WORD_OUTPUTS = {"intBitsToFloat", "uintBitsToFloat", "unpackHalf2x16"}


def integer_color():
    # Split 96 bits over four exactly representable 24-bit numbers. Keeping
    # the high bytes separately also observes each sign and exponent bit.
    words = [f"uint(outp[0].{lane})" for lane in "xyz"]
    low = [f"float({word} & 16777215u)" for word in words]
    high = " | ".join(f"(({word} >> 24u) << {8*j}u)" for j, word in enumerate(words))
    return f"vec4({', '.join(low)}, float({high}))"


def _f32(value):
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _casts(k):
    # Include both signed zeros and nonzero low mantissa bits in all lanes.
    def bits(i):
        if i < 2:
            return i << 31
        return ((i & 1) << 31) | (119 + i) << 23 | ((i * 0x1E35A7) & 0x7FFFFF)

    words = tuple(bits((k + j) % 16) for j in (0, 5, 11))
    signed = tuple(x if x < 2**31 else x - 2**32 for x in words)
    low = tuple(x & 0xFFFFFF for x in words)
    high = sum((x >> 24) << (8 * j) for j, x in enumerate(words))
    classified = (
        0,
        0xFF800000,
        0x7FC00001,
        0x7F7FFFFF,
        0x80000000,
        0x7F800000,
        0xFFC00000,
        0xFF7FFFFF,
    )
    samples = tuple(classified[(k + j) % len(classified)] for j in (0, 1, 3))
    magnitudes = tuple(x & 0x7FFFFFFF for x in samples)
    return {
        "floatBitsToInt": (words, (*low, high)),
        "floatBitsToUint": (words, (*low, high)),
        "intBitsToFloat": (signed, (*words, _bits(3))),
        "uintBitsToFloat": (words, (*words, _bits(3))),
        "isinf": (samples, (*(x == 0x7F800000 for x in magnitudes), 3)),
        "isnan": (samples, (*(x > 0x7F800000 for x in magnitudes), 3)),
    }


def values(k):
    # Include saturation on both sides without half-integer rounding ties.
    source = (
        -2,
        -1,
        -0.75,
        -0.125,
        0,
        0.0625,
        0.125,
        0.25,
        0.375,
        0.625,
        0.75,
        0.875,
        1,
        1.125,
        1.5,
        2,
    )
    a, b = source[k], source[(k + 5) % 16]
    half = tuple(struct.unpack("<2H", struct.pack("<2e", a, b)))
    data = _casts(k)
    data["packHalf2x16"] = (a, b), (*half, 2, 3)
    data["unpackHalf2x16"] = (half[0] | half[1] << 16,), (
        _bits(a),
        _bits(b),
        _bits(2),
        _bits(3),
    )
    for fmt, minimum, scale in (("Snorm", -1, 32767), ("Unorm", 0, 65535)):
        halves = tuple(round(scale * max(minimum, min(1, x))) & 65535 for x in (a, b))
        data[f"pack{fmt}2x16"] = (a, b), (*halves, 2, 3)
        integers = (
            0,
            1,
            2,
            3,
            15,
            31,
            127,
            255,
            256,
            8192,
            16384,
            32766,
            32767,
            32768,
            32769,
            65535,
        )
        lo, hi = integers[k], integers[(k + 7) % 16]

        def decode(x):
            if minimum < 0 and x >= 32768:
                x -= 65536
            return _f32(max(minimum, x / scale))

        data[f"unpack{fmt}2x16"] = (lo | hi << 16,), (decode(lo), decode(hi), 2, 3)
    return data
