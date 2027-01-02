"""A binary64 copy must preserve every bit, including NaN payloads and signed zero."""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl

from .double_values import assert_same_values, has_no_double
from .test_byte_address_buffers import _run_metal

SOURCE = """
__device__ void route(double* dst, const double* src, double fill, unsigned i) {
    dst[i] = i == 6 ? fill : src[i];
}
extern "C" __global__ void scatter(const double* src, double* dst, double fill) {
    unsigned i = threadIdx.x;
    route(dst, src, fill, i);
}
"""

WORDS = (
    0,
    1,
    0x7FF0000000000001,
    0x8000000000000000,
    0x7FFAAAAAAAAAC0DE,
    0xFFF0000000000000,
    0x0102030405060708,
    0xFFFFFFFFFFFFFFFF,
)
FILL = 0xFFF40000000000FE


def _translate(tmp_path, suffix, source=SOURCE):
    path = tmp_path / ("scatter." + suffix)
    path.write_text(source)
    return crosstl.translate(str(path), backend="metal", format_output=False)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_buffer_and_scalar_slots_stay_eight_bytes(tmp_path, suffix):
    code = _translate(tmp_path, suffix)
    assert not re.search(r"\b(double|float|half)\b", code)
    assert "const device uint64_t* src [[buffer(0)]]" in code
    assert "device uint64_t* dst [[buffer(1)]]" in code
    if suffix == "cu":
        assert "uint64_t fill;" in code
        assert "constant scatter_Args& scatter_Args [[buffer(2)]]" in code
    else:
        assert "constant uint64_t& fill [[buffer(2)]]" in code
    assert re.search(r"dst_?\[i\] = i == 6 \? fill : src_?\[i\];", code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_ternary_between_two_buffer_reads_is_a_copy(tmp_path, suffix):
    source = SOURCE.replace("double fill", "const double* fill").replace(
        "? fill :", "? fill[i] :"
    )
    code = _translate(tmp_path, suffix, source)
    assert "const device uint64_t* fill [[buffer(2)]]" in code
    assert "double" not in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "statement",
    [
        "dst[i] = src[i] + fill;",
        "dst[i] += src[i];",
        "dst[i] = src[i] ? src[i] : fill;",
        "dst[i] = i ? src[i] : i;",
        "dst[i] = (float)src[i];",
        "dst[i] = -src[i];",
        "dst[i] = src[i]; dst[i + 1] = 1.0;",
        "dst[i] = src[i]; ++dst[i];",
        "dst[i] = src[i]; if (fill == 0) dst[i] = fill;",
        "dst[i] = src[i]; unsigned converted = (dst[i] = fill);",
    ],
)
def test_numeric_operations_compute_in_integers(tmp_path, suffix, statement):
    """The words are copied, never added or compared as integers."""
    source = SOURCE.replace("dst[i] = i == 6 ? fill : src[i];", statement)
    assert has_no_double(_translate(tmp_path, suffix, source))
    # The value harness has no buffer for a scalar argument, and groups that write ``dst[i + 1]`` need their own two.
    source = source.replace("double* dst, double fill)", "double* dst)")
    source = source.replace("route(dst, src, fill, i)", "route(dst, src, 0.0, 2 * i)")
    # Mesa takes the ``float`` of a ``double`` for the ``double``, so every value here is a ``float``.
    items = [1.25, -0.0, 0.0, -3.5, 2.0**90, 7.0, 0.375, 2.0]
    buffers = [("d", items), ("d", [5.5, -1.0, 4.0, -0.0, 3.0, 1.0, 8.0, 0.0, 9.0])]
    assert_same_values(tmp_path, source, buffers, 4, "." + suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_an_argument_is_converted_at_a_helper_call(tmp_path, suffix):
    source = SOURCE.replace("route(dst, src, fill, i);", "route(dst, src, i, i);")
    code = _translate(tmp_path, suffix, source)
    assert "route(dst, src, cgl_double_from_uint(i), i);" in code
    assert has_no_double(code)


@pytest.mark.skipif(shutil.which("xcrun") is None, reason="needs the Metal compiler")
@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_metal_compiler_accepts_copy(tmp_path, suffix):
    (tmp_path / "copy.metal").write_text(_translate(tmp_path, suffix))
    result = subprocess.run(
        ["xcrun", "-sdk", "macosx", "metal", "-c", "copy.metal", "-o", "copy.air"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if "unable to find utility" in result.stderr:
        pytest.skip("the Metal toolchain is not installed")
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_metal_moves_nan_payloads_subnormals_and_signed_zero(tmp_path, suffix):
    code = _translate(tmp_path, suffix)
    guard = b"\xa5" * 16
    buffers = {
        "src": struct.pack("<8Q", *WORDS) + guard,
        "dst": bytes(64) + guard,
        "scatter_Args" if suffix == "cu" else "fill": struct.pack("<Q", FILL) + guard,
    }
    actual = _run_metal(code, buffers, threads=len(WORDS))
    expected = struct.pack("<8Q", *WORDS[:6], FILL, WORDS[7])
    assert actual == {**buffers, "dst": expected + guard}
