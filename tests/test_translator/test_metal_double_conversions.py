"""Check CUDA and HIP buffer conversions at binary32 rounding boundaries."""

import re
import struct

import pytest

import crosstl
from crosstl.translator.codegen.metal_refusals import MetalLoweringRefused

from .test_byte_address_buffers import _run_metal


def _kernel(src, dst, body="y[i] = x[i];", name="convert"):
    return f"""
extern "C" __global__ void {name}(const {src}* x, {dst}* y) {{
    unsigned i = threadIdx.x;
    {body}
}}
"""


def _translate(tmp_path, suffix, source, entry=None):
    path = tmp_path / ("cast." + suffix)
    path.write_text(source)
    return crosstl.translate(
        str(path), backend="metal", entry_point=entry, format_output=False
    )


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,dst,helper",
    [("float", "double", "from_float"), ("double", "float", "to_float")],
)
def test_conversion_shared_with_strided_load(tmp_path, suffix, src, dst, helper):
    body = "if (i == 0) y[i] = x[i]; else y[i] = x[i * 3];"
    code = _translate(tmp_path, suffix, _kernel(src, dst, body))
    name = "cgl_binary64_" + helper
    assert code.count(name + "(") == 3
    assert f"y[i] = {name}(x[i]);" in code
    assert f"y[i] = {name}(x[i * 3]);" in code
    assert "uint64_t" in code
    assert not re.search(r"\b(double|half)\b", code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_scope_before_proving_conversions(tmp_path, suffix):
    source = _kernel("float", "double") + _kernel(
        "double", "double", "y[i] = x[i] * x[i];", name="square"
    )
    code = _translate(tmp_path, suffix, source, "convert")
    assert "cgl_binary64_from_float(x[i])" in code
    assert "square" not in code
    for entry in (None, "square"):
        with pytest.raises(MetalLoweringRefused, match="double-precision value"):
            _translate(tmp_path, suffix, source, entry)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
def test_conversion_does_not_repeat_or_capture_index(tmp_path, suffix):
    body = "unsigned cgl_binary64_from_float = i; y[i] = x[cgl_binary64_from_float++];"
    code = _translate(tmp_path, suffix, _kernel("float", "double", body))
    assert code.count("cgl_binary64_from_float++") == 1
    assert "cgl_binary64_from_float_1(x[cgl_binary64_from_float++])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,dst,body",
    [
        ("int", "double", "y[i] = x[i];"),
        ("double", "unsigned", "y[i] = x[i];"),
        ("float", "double", "y[i] = x[i] + x[i];"),
        ("double", "float", "y[i] = x[i] * x[i];"),
        ("double", "float", "y[i] += x[i];"),
        ("float", "double", "y[i] = (y[i+1] = x[i]);"),
    ],
)
def test_unproven_conversions_still_refused(tmp_path, suffix, src, dst, body):
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, _kernel(src, dst, body))


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,dst,function",
    [
        ("float", "double", "unsigned asuint(float v) { return 0u; }"),
        ("float", "double", "int findMSB(unsigned v) { return -1; }"),
        ("double", "float", "float asfloat(unsigned v) { return 0.0f; }"),
    ],
)
def test_never_call_a_user_function_for_a_bit_operation(
    tmp_path, suffix, src, dst, function
):
    source = "__device__ " + function + "\n" + _kernel(src, dst)
    with pytest.raises(MetalLoweringRefused, match="double-precision value"):
        _translate(tmp_path, suffix, source)


# Include signed zeros, boundary subnormals, infinities and both quiet
# and signaling NaNs. Check the sign and payload after quieting.
_WIDEN = [
    (0x00000000, 0x0000000000000000),
    (0x80000000, 0x8000000000000000),
    (0x00000001, 0x36A0000000000000),
    (0x007FFFFF, 0x380FFFFFC0000000),
    (0x00800000, 0x3810000000000000),
    (0x7F7FFFFF, 0x47EFFFFFE0000000),
    (0x7F800000, 0x7FF0000000000000),
    (0xFF800001, 0xFFF8000020000000),
    (0xFFC54321, 0xFFF8A86420000000),
]

# Test halfway cases and adjacent words at zero, the smallest normal,
# 1.0 and the overflow threshold. Round once to nearest with ties to even.
_NARROW = [(y, x) for x, y in _WIDEN if x != 0xFF800001] + [
    (0x3690000000000000, 0x00000000),
    (0x3690000000000001, 0x00000001),
    (0xB690000000000000, 0x80000000),
    (0x36A8000000000000, 0x00000002),
    (0x380FFFFFDFFFFFFF, 0x007FFFFF),
    (0x380FFFFFE0000000, 0x00800000),
    (0x3FF0000010000000, 0x3F800000),
    (0x3FF0000010000001, 0x3F800001),
    (0x3FF0000030000000, 0x3F800002),
    (0xBFF0000030000000, 0xBF800002),
    (0x47EFFFFFEFFFFFFF, 0x7F7FFFFF),
    (0x47EFFFFFF0000000, 0x7F800000),
    (0xFFF0000000000001, 0xFFC00000),
]


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("widen", [True, False])
def test_metal_conversions(tmp_path, suffix, widen):
    source, target, inputs, outputs, cases = (
        ("float", "double", "I", "Q", _WIDEN)
        if widen
        else ("double", "float", "Q", "I", _NARROW)
    )
    code = _translate(tmp_path, suffix, _kernel(source, target))
    guard = b"\x5a" * 32
    raw = struct.pack(f"<{len(cases)}{inputs}", *(x for x, _ in cases))
    expected = struct.pack(f"<{len(cases)}{outputs}", *(y for _, y in cases))
    buffers = {"x": raw + guard, "y": b"\xa5" * len(expected) + guard}
    actual = _run_metal(code, buffers, threads=len(cases))
    assert actual == {"x": raw + guard, "y": expected + guard}
