"""A Metal entry and its helper must agree on the stride of a bound array."""

import pytest

import crosstl

from .test_byte_address_buffers import _run_metal


def _reverse(tmp_path, suffix, element):
    source = tmp_path / ("reverse." + suffix)
    source.write_text(
        f"""
#include <stdint.h>
__device__ {element} read_one(const {element}* arg, unsigned i) {{
    return arg[5u - i];
}}
extern "C" __global__ void reverse(const {element}* __restrict__ x,
                                  {element}* __restrict__ y) {{
    unsigned i = threadIdx.x;
    y[i] = read_one(x, i);
}}
""",
        encoding="utf-8",
    )
    return crosstl.translate(str(source), backend="metal", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "element,storage",
    [
        ("int8_t", "char"),
        ("uint8_t", "uchar"),
        ("int16_t", "short"),
        ("uint16_t", "ushort"),
        ("uchar2", "uchar2"),
        ("char4", "char4"),
        ("short2", "short2"),
        ("ushort4", "ushort4"),
        ("uint32_t", "uint"),
        ("int64_t", "int64_t"),
    ],
)
def test_bound_array_stride_matches_device_helper(tmp_path, suffix, element, storage):
    code = _reverse(tmp_path, suffix, element)
    assert f"const device {storage}* __restrict x [[buffer(0)]]" in code
    assert f"device {storage}* __restrict y [[buffer(1)]]" in code
    assert f"read_one(const device {storage}* arg, uint i)" in code
    assert "read_one(x, i)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "element,width", [("int8_t", 1), ("uint16_t", 2), ("uchar2", 2), ("short2", 4)]
)
def test_reverse_six_elements_without_touching_padding(
    tmp_path, suffix, element, width
):
    code = _reverse(tmp_path, suffix, element)
    raw = bytes((127 + 31 * i) % 256 for i in range(6 * width))
    guard = b"\x5a" * 48
    buffers = {"x": raw + guard, "y": b"\xa5" * len(raw) + guard}
    expected = b"".join(raw[i : i + width] for i in range(5 * width, -1, -width))
    assert _run_metal(code, buffers, threads=6) == {
        "x": raw + guard,
        "y": expected + guard,
    }
