"""Metal frexp must keep half infinities and NaNs when lowered to GLSL."""

import math
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void split_parts(device const uint* values [[buffer(0)]],
                        device uint* results [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
    uint base = i * 4;
    half4 x = half4(half(as_type<float>(values[base])), half(as_type<float>(values[base + 1])),
                    half(as_type<float>(values[base + 2])), half(as_type<float>(values[base + 3])));
    int4 exponent;
    int e;
    half4 m = frexp(x, exponent);
    half f = frexp(x.x, e);
    results[10 * i] = as_type<uint>(float(m.x));
    results[10 * i + 1] = as_type<uint>(float(m.y));
    results[10 * i + 2] = as_type<uint>(float(m.z));
    results[10 * i + 3] = as_type<uint>(float(m.w));
    results[10 * i + 4] = uint(exponent.x + 32);
    results[10 * i + 5] = uint(exponent.y + 32);
    results[10 * i + 6] = uint(exponent.z + 32);
    results[10 * i + 7] = uint(exponent.w + 32);
    results[10 * i + 8] = as_type<uint>(float(f));
    results[10 * i + 9] = uint(e + 32);
}"""


def _translate(tmp_path, source):
    path = tmp_path / "split.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend="opengl", format_output=False)


@pytest.mark.parametrize("width", [2, 3, 4])
def test_scalar_and_vector_helpers_avoid_local_names(tmp_path, width):
    source = SOURCE.split("    uint base", 1)[0] + f"""
    int crossgl_frexp_half1 = 0;
    int crossgl_frexp_half{width} = 0;
    int{width} exponent;
    int e;
    half{width} x = half{width}(as_type<float>(values[i]));
    half{width} m = frexp(x, exponent);
    half f = frexp(x.x, e);
    results[i] = uint(e + exponent.x + crossgl_frexp_half1 + crossgl_frexp_half{width})
                 + as_type<uint>(float(m.x + f));
}}"""
    code = _translate(tmp_path, source)
    assert "float crossgl_frexp_half1_2(" in code
    assert f"vec{width} crossgl_frexp_half{width}_2(" in code
    assert "frexp(mix(" in code


def test_float_operands_still_use_native_glsl_frexp(tmp_path):
    code = _translate(tmp_path, SOURCE.replace("half", "float"))
    assert "crossgl_frexp_half" not in code
    assert "frexp(x, exponent)" in code
    assert "frexp(x.x, e)" in code


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_half_scalar_swizzle_and_mixed_vector_lanes(tmp_path):
    # Rotate special values into the scalar lane too. Check both zeros
    # bit for bit and the two ends of the finite binary16 range.
    values = [
        math.inf,
        -math.inf,
        math.nan,
        3.5,
        -math.inf,
        -0.0,
        2**-24,
        65504.0,
        math.nan,
        -(2**-24),
        0.0,
        -65504.0,
        -0.0,
        1.0,
        -0.625,
        2**-14,
        2**-24,
        math.nan,
        17.0,
        -math.inf,
    ]
    groups = len(values) // 4
    inputs = list(map(_word, values))
    guards = [0xDEADBEEF] * 8
    unchanged, result = kernel_values(
        tmp_path,
        SOURCE,
        "opengl",
        [("I", inputs), ("I", [0xFFFFFFFF] * (groups * 10) + guards)],
        groups,
        source_options={"threadgroup_size": (1, 1, 1)},
    )
    assert list(unchanged) == inputs
    assert list(result[groups * 10 :]) == guards
    for index, value in enumerate(values):
        group, lane = divmod(index, 4)
        significand, exponent = math.frexp(value)
        pairs = [(lane, lane + 4)]
        if lane == 0:
            pairs.append((8, 9))
        for m, e in pairs:
            word = result[10 * group + m]
            if math.isnan(value):
                assert math.isnan(struct.unpack("<f", struct.pack("<I", word))[0])
            else:
                assert word == _word(significand)
            if math.isfinite(value):
                assert result[10 * group + e] == 32 + exponent
