"""Check CUDA and HIP buffer conversions at binary64 rounding boundaries."""

import math
import re
import struct

import pytest

import crosstl

from .double_values import assert_same_values, has_no_double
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
    [
        ("float", "double", "from_float"),
        ("double", "float", "to_float"),
        ("int", "double", "from_int"),
        ("double", "unsigned", "to_uint"),
        ("int64_t", "double", "from_int64_t"),
        ("double", "uint64_t", "to_uint64_t"),
    ],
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
@pytest.mark.parametrize(
    "src,dst,helper",
    [
        ("float", "double", "from_float"),
        ("int", "double", "from_int"),
        ("double", "unsigned", "to_uint"),
    ],
)
def test_scope_before_proving_conversions(tmp_path, suffix, src, dst, helper):
    source = _kernel(src, dst) + _kernel(
        "double", "double", "y[i] = x[i] * x[i];", name="square"
    )
    code = _translate(tmp_path, suffix, source, "convert")
    assert f"cgl_binary64_{helper}(x[i])" in code
    assert "square" not in code
    for entry in (None, "square"):
        code = _translate(tmp_path, suffix, source, entry)
        assert "cgl_double_mul(" in code
        assert has_no_double(code)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,helper",
    [("float", "cgl_binary64_from_float"), ("unsigned", "cgl_binary64_from_uint")],
)
def test_conversion_does_not_repeat_or_capture_index(tmp_path, suffix, src, helper):
    body = f"unsigned {helper} = i; y[i] = x[{helper}++];"
    code = _translate(tmp_path, suffix, _kernel(src, "double", body))
    assert code.count(helper + "++") == 1
    assert f"{helper}_1(x[{helper}++])" in code


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,dst,body",
    [
        ("int", "double", "y[i] = x[i] + x[i];"),
        ("double", "unsigned", "y[i] = x[i] * x[i];"),
        ("int", "double", "y[i] = (y[i+1] = x[i]);"),
        ("double", "unsigned", "y[i] += x[i];"),
        ("bool", "double", "y[i] = x[i];"),
        ("double", "bool", "y[i] = x[i];"),
        ("float", "double", "y[i] = x[i] + x[i];"),
        ("double", "float", "y[i] = x[i] * x[i];"),
        ("double", "float", "y[i] += x[i];"),
        ("float", "double", "y[i] = (y[i+1] = x[i]);"),
    ],
)
def test_conversions_in_arithmetic_compute_in_integers(
    tmp_path, suffix, src, dst, body
):
    source = _kernel(src, dst, body)
    assert has_no_double(_translate(tmp_path, suffix, source))
    if "bool" in (src, dst):
        return
    kinds = {"int": "i", "unsigned": "I", "float": "f", "double": "d"}
    buffers = [(kinds[src], [3] * 8), (kinds[dst], [2] * 8)]
    if src == "double" and dst == "float":
        buffers[0] = ("d", [1.1, -0.0, 1e-30, 3.0, 1e30, -7.25, 0.1, 1 / 3])
    assert_same_values(tmp_path, source, buffers, 7, "." + suffix)


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize(
    "src,dst,function",
    [
        ("float", "double", "unsigned asuint(float v) { return 0u; }"),
        ("float", "double", "int findMSB(unsigned v) { return -1; }"),
        ("int", "double", "int findMSB(unsigned v) { return -1; }"),
        ("uint64_t", "double", "unsigned clz(unsigned v) { return 0u; }"),
        ("double", "float", "float asfloat(unsigned v) { return 0.0f; }"),
    ],
)
def test_never_call_a_user_function_for_a_bit_operation(
    tmp_path, suffix, src, dst, function
):
    source = "__device__ " + function + "\n" + _kernel(src, dst)
    assert has_no_double(_translate(tmp_path, suffix, source))
    kind, items = {
        "float": ("f", [1.5, -3e-20, 7e30, 0.0]),
        "int": ("i", [1, -5, 2147483647, 0]),
        "uint64_t": ("Q", [1, 5, 2**64 - 1, 2**40 + 1]),
        "double": ("d", [1.1, -3e-20, 7e30, 0.0]),
    }[src]
    buffers = [(kind, items), (dst[0], [9.0] * 4)]
    assert_same_values(tmp_path, source, buffers, 4, "." + suffix)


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


_INTEGER_TYPES = [
    ("int8_t", "char", "b"),
    ("uint8_t", "uchar", "B"),
    ("int16_t", "short", "h"),
    ("uint16_t", "ushort", "H"),
    ("int", "int", "i"),
    ("unsigned", "uint", "I"),
    ("int64_t", "int64_t", "q"),
    ("uint64_t", "uint64_t", "Q"),
]


def _integer_kernel(integer):
    return f"""
extern "C" __global__ void both(const {integer}* x, double* wide,
                               const double* y, {integer}* narrow) {{
    unsigned i = threadIdx.x;
    wide[i] = x[i];
    narrow[i] = y[i];
}}
"""


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("integer,storage,fmt", _INTEGER_TYPES)
def test_integer_conversions_preserve_buffer_widths(
    tmp_path, suffix, integer, storage, fmt
):
    code = _translate(tmp_path, suffix, _integer_kernel(integer))
    assert f"const device {storage}* x" in code
    assert f"device {storage}* narrow" in code
    assert "const device uint64_t* y" in code
    assert "device uint64_t* wide" in code
    assert "cgl_binary64_from_" in code and "cgl_binary64_to_" in code
    assert code.count("x[i]") == code.count("y[i]") == 1
    assert not re.search(r"\b(double|float|half)\b", code)
    # Loads through 32 bits always convert exactly.
    assert ("half_ulp" in code) == (struct.calcsize(fmt) == 8)


def _integer_inputs(fmt):
    bits = 8 * struct.calcsize(fmt)
    signed = fmt.islower()
    top = 1 << (bits - int(signed))
    values = [0, 1, top // 2, top - 1]
    if signed:
        values.extend([-1, -top, 1 - top])
    if bits == 64:
        # Halfway on either side of an even significand and a rounding carry.
        ties = [(1 << 53) + 1, (1 << 53) + 3, (1 << 54) - 1]
        values.extend(ties)
        if signed:
            values.extend(-x for x in ties)
    return values


def _truncation_cases(fmt, cuda):
    bits = 8 * struct.calcsize(fmt)
    signed = fmt.islower()
    top = 1 << (bits - int(signed))
    values = [0.0, -0.0, 5e-324, 0.999, 1.999, math.nextafter(float(top), 0.0)]
    if signed:
        values.extend([-1.999, float(-top)])
    cases = [(v, int(v)) for v in values]
    if cuda:
        # NVCC uses cvt.rzi.{s,u}{32,64}.f64 followed by a store. PTX
        # clamps infinities, while NaN sets the high bit before truncation.
        high_bit = (1 << (bits - 1)) if bits >= 32 else 0
        if signed:
            high_bit = -high_bit
        cases.extend(
            [
                (math.nan, high_bit),
                (-math.inf, high_bit if signed else 0),
                (math.inf, -1 if signed and bits < 32 else top - 1),
            ]
        )
    return cases


@pytest.mark.parametrize("suffix", ["cu", "hip"])
@pytest.mark.parametrize("integer,storage,fmt", _INTEGER_TYPES)
def test_integer_rounding_and_truncation(tmp_path, suffix, integer, storage, fmt):
    code = _translate(tmp_path, suffix, _integer_kernel(integer))
    inputs = _integer_inputs(fmt)
    cases = _truncation_cases(fmt, suffix == "cu")
    count = max(len(inputs), len(cases))
    inputs += [0] * (count - len(inputs))
    cases += [(0.0, 0)] * (count - len(cases))
    guard = b"\x5a" * 32

    def pack(kind, data):
        return struct.pack(f"<{count}{kind}", *data) + guard

    buffers = {
        "x": pack(fmt, inputs),
        "wide": b"\xa5" * (count * 8) + guard,
        "y": pack("d", [value for value, _ in cases]),
        "narrow": b"\xa5" * (count * struct.calcsize(fmt)) + guard,
    }
    expected = dict(
        buffers,
        wide=pack("d", [float(x) for x in inputs]),
        narrow=pack(fmt, [value for _, value in cases]),
    )
    assert _run_metal(code, buffers, threads=count) == expected
