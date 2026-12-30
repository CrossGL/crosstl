"""Direct CUDA and HIP half conversions must round once at the buffer width."""

import math
import re
import struct

import pytest

from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

from .test_byte_address_buffers import _run_metal
from .test_metal_double_conversions import _kernel, _translate

_FORMATS = [
    ("cu", "__half", "half"),
    ("hip", "__half", "half"),
    ("cu", "__nv_bfloat16", "bfloat"),
]


def _both(scalar):
    return f"""
extern "C" __global__ void both(const {scalar}* x, double* wide,
                               const double* y, {scalar}* narrow) {{
    unsigned i = threadIdx.x;
    wide[i] = x[i];
    narrow[i] = y[i];
}}
"""


@pytest.mark.parametrize("suffix,scalar,storage", _FORMATS)
def test_conversions_keep_source_rules_after_entry_selection(
    tmp_path, suffix, scalar, storage
):
    standalone = _translate(tmp_path, suffix, _both(scalar))
    mixed = _both(scalar) + _kernel(
        "double", "double", "y[i] = x[i] + x[i];", name="add"
    )
    selected = _translate(tmp_path, suffix, mixed, "both")
    for code in (standalone, selected):
        assert f"const device {storage}* x" in code
        assert f"device {storage}* narrow" in code
        assert "const device uint64_t* y" in code
        assert "device uint64_t* wide" in code
        assert "as_type<ushort>(value)" in code
        assert f"as_type<{storage}>" in code
        assert ("32767u" in code) == (suffix == "cu")
        assert not re.search(r"\b(double|float)\b", code)
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, mixed)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_conversion_does_not_call_a_user_bitcast(tmp_path, suffix):
    source = "__device__ int as_type(int v) { return v; }\n" + _both("__half")
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


def _double_word(value):
    return struct.unpack("<Q", struct.pack("<d", value))[0]


def _words(suffix, storage):
    # Each midpoint and the next larger double round to the same float.
    # A conversion through float would miss the extra bit in the latter.
    if storage == "half":
        fraction, bias, one, infinity = 10, 15, 0x3C00, 0x7C00
        widened_nan = 0x7FFFFFFFE0000000 if suffix == "cu" else 0xFFF8040000000000
    else:
        fraction, bias, one, infinity = 7, 127, 0x3F80, 0x7F80
        widened_nan = 0xFFF8200000000000
    step = 2.0 ** (1 - bias - fraction)
    normal = 1 << fraction
    maximum = 2.0 ** (bias + 1) - 2.0 ** (bias - fraction)
    widening = [
        (0, 0.0),
        (0x8000, -0.0),
        (1, step),
        (normal - 1, (normal - 1) * step),
        (normal, normal * step),
        (one, 1.0),
        (infinity - 1, maximum),
        (infinity, math.inf),
        (0x8000 | infinity, -math.inf),
    ]
    wide = [(word, _double_word(value)) for word, value in widening]
    wide.append((0x8000 | infinity | 1, widened_nan))
    small_tie = step / 2
    normal_tie = 1.0 + 2.0 ** (-1 - fraction)
    overflow = maximum + 2.0 ** (bias - fraction - 1)
    narrowing = [
        (-0.0, 0x8000),
        (small_tie, 0),
        (math.nextafter(small_tie, math.inf), 1),
        ((normal - 0.5) * step, normal),
        (normal_tie, one),
        (math.nextafter(normal_tie, math.inf), one + 1),
        (1.0 + 3 * 2.0 ** (-1 - fraction), one + 2),
        (math.nextafter(overflow, 0.0), infinity - 1),
        (-overflow, 0x8000 | infinity),
    ]
    narrow = [(_double_word(value), word) for value, word in narrowing]
    narrow.append((0xFFF0040000000000, 0x7FFF if suffix == "cu" else 0xFE01))
    return wide, narrow


@pytest.mark.parametrize("suffix,scalar,storage", _FORMATS)
def test_half_conversion_boundaries_on_metal(tmp_path, suffix, scalar, storage):
    code = _translate(tmp_path, suffix, _both(scalar))
    wide, narrow = _words(suffix, storage)
    count = len(wide)
    guard = b"\x5a" * 32

    def pack(kind, data):
        return struct.pack(f"<{count}{kind}", *data) + guard

    buffers = {
        "x": pack("H", [x for x, _ in wide]),
        "wide": b"\xa5" * (8 * count) + guard,
        "y": pack("Q", [y for y, _ in narrow]),
        "narrow": b"\xa5" * (2 * count) + guard,
    }
    expected = dict(
        buffers,
        wide=pack("Q", [result for _, result in wide]),
        narrow=pack("H", [result for _, result in narrow]),
    )
    assert _run_metal(code, buffers, threads=count) == expected
