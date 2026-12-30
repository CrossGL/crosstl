"""CUDA and HIP scalar references to a vector component in Metal storage."""

import struct

import pytest

import crosstl

from .test_byte_address_buffers import _run_metal

SOURCE = """
struct Pair { half2 ds; };
extern "C" __global__ void update(Pair *y, const float *x) {
    unsigned i = threadIdx.x;
    reinterpret_cast<half&>(y[i + 1].ds.x) = x[i];
    reinterpret_cast<half&>(y[i + 1].ds.y) = x[63 - i];
}
"""


def _translate(tmp_path, suffix, source):
    path = tmp_path / ("lanes." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_store_through_the_lane_without_taking_its_address(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    assert "half2 ds;" in code
    assert "y[i + 1].ds.x = x[i];" in code
    assert "y[i + 1].ds.y = x[63 - i];" in code
    assert "reinterpret_cast" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_component_read_and_write_evaluate_the_index_once(tmp_path, suffix):
    source = SOURCE.replace("half", "float").replace("float2", "float4")
    source = source.replace("y[i + 1].ds.x", "y[i++].ds.z")
    source = source.replace("x[i];", "x[0];").replace(
        "x[63 - i];", "reinterpret_cast<const float&>(y[i].ds.w);"
    )
    code = _translate(tmp_path, suffix, source)
    assert code.count("i++") == 1
    assert "y[i++].ds.z = x[0];" in code
    assert "y[i + 1].ds.y = y[i].ds.w;" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_an_ordinary_struct_member_named_x_remains_addressable(tmp_path, suffix):
    source = SOURCE.replace("half2 ds;", "struct { half x; half y; } ds;")
    code = _translate(tmp_path, suffix, source)
    assert "reinterpret_cast<device half*>(&y[i + 1].ds.x)" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_vector_component_references_on_metal(tmp_path, suffix):
    code = _translate(tmp_path, suffix, SOURCE)
    values = [(i - 32) * 0.125 for i in range(64)]
    values[6:10] = [-0.0, 65504.0, -65504.0, 2**-14]
    raw = struct.pack("<64f", *values)
    expected = b"".join(
        struct.pack("<ee", x, y) for x, y in zip(values, reversed(values))
    )
    guard = bytes.fromhex("29a537d1")
    buffers = {"x": raw, "y": guard + b"\x55" * len(expected) + guard}
    assert _run_metal(code, buffers, threads=64) == dict(
        buffers, y=guard + expected + guard
    )
