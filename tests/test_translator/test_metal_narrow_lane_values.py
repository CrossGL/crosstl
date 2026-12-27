"""Metal's SIMD-group and quad-group functions of 8- and 16-bit integers, which Metal output refused."""

import re

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void k(device TYPE* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    data[i] = CALL;
}
"""
TYPES = ("ushort", "short2", "uchar3", "char4")


def _metal(tmp_path, source, suffix=".metal"):
    path = tmp_path / f"k{suffix}"
    path.write_text(source)
    return re.sub(r"\s+", " ", crosstl.translate(str(path), backend="metal"))


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize(
    "function",
    [
        "simd_sum",
        "simd_max",
        "simd_or",
        "simd_prefix_exclusive_sum",
        "simd_broadcast_first",
        "quad_sum",
    ],
)
def test_functions_of_one_value(tmp_path, name, function):
    text = _metal(
        tmp_path, SOURCE.replace("TYPE", name).replace("CALL", f"{function}(data[i])")
    )
    call = rf"{function}\(data\[i\]\)"
    assert re.search(rf"data\[i\] = (?:{call}|{name}\({call}\));", text)


@pytest.mark.parametrize("name", TYPES)
@pytest.mark.parametrize(
    "function", ["simd_shuffle_down", "simd_shuffle", "quad_broadcast"]
)
def test_shuffles(tmp_path, name, function):
    call = f"{function}(data[i], ushort(1))"
    text = _metal(tmp_path, SOURCE.replace("TYPE", name).replace("CALL", call))
    assert re.search(rf"data\[i\] = (?:{name}\( ?)?{function}\( ?data\[i\], ", text)


def test_shuffle_of_the_bits_of_a_bfloat(tmp_path):
    """candle's own ``simd_shuffle_down`` for ``bfloat``, which the library has no overload for."""
    text = _metal(
        tmp_path,
        """#include <metal_stdlib>
using namespace metal;
bfloat simd_shuffle_down(bfloat value, ushort delta) {
    return as_type<bfloat>(simd_shuffle_down(as_type<ushort>(value), delta));
}
kernel void k(device bfloat* data [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    data[i] = simd_shuffle_down(data[i], ushort(4));
}
""",
    )
    assert re.search(r"simd_shuffle_down\( ?as_type<ushort>\(value\), ", text)
    assert re.search(
        r"data\[i\] = (?:\w+\( ?)?simd_shuffle_down_fn\( ?data\[i\], ", text
    )


def test_a_scan_of_masked_lanes(tmp_path):
    text = _metal(
        tmp_path,
        """shader Scan {
    compute {
        layout(local_size_x = 8) in;
        buffer uint16* data;
        void main() {
            uint i = gl_LocalInvocationIndex;
            data[i] = WaveMultiPrefixSum(data[i], uvec4(15u, 0u, 0u, 0u));
        }
    }
}
""",
        ".cgl",
    )
    assert re.search(r"__crossgl_metal_wave_multi_prefix_sum\( ?data\[i\], ", text)
