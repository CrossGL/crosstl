"""Metal's integer and half functions on every operand type, with the values each target computes."""

import math
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
OPTIONS = {"source_options": {"threadgroup_size": (1, 1, 1)}}
BITS = {
    "char": 8,
    "uchar": 8,
    "short": 16,
    "ushort": 16,
    "int": 32,
    "uint": 32,
    "long": 64,
    "ulong": 64,
}
WORDS = [5, -7, 100, 0, 0x7FFFFFFF]
INSERTED = [3, 2, -13, 7, 1]


def wrapped(value, name):
    bits = BITS[name]
    value &= (1 << bits) - 1
    return value - (1 << bits) if name[0] != "u" and value >> (bits - 1) else value


def field(value, offset, count, name):
    value = (value & ((1 << BITS[name]) - 1)) >> offset & ((1 << count) - 1)
    if name[0] != "u" and count and value >> (count - 1):
        value -= 1 << count
    return value


def inserted(value, insert, offset, count, name):
    mask = ((1 << count) - 1) << offset
    return wrapped(value & ~mask | insert << offset & mask, name)


def expected_values(value, insert, name):
    bits = BITS[name]
    unsigned = value & ((1 << bits) - 1)
    return [
        field(value, 1, 3, name),
        field(value, 2, bits - 2, name),
        field(value, 3, 0, name),
        inserted(value, insert, 2, 3, name),
        inserted(value, insert, 1, 0, name),
        wrapped(bits - unsigned.bit_length(), name),
        (unsigned & -unsigned).bit_length() - 1 if unsigned else bits,
        wrapped(abs(value), name),
        int(not value),
    ]


@pytest.mark.parametrize("lanes", ["", "3"])
@pytest.mark.parametrize("name", BITS)
@pytest.mark.parametrize("target", TARGETS)
def test_integer_functions_take_every_width(tmp_path, target, name, lanes):
    if target == "directx" and BITS[name] == 64 and lanes:
        pytest.skip("the scalar case covers DXC's 64-bit integers")
    lane = ".y" if lanes else ""
    source = f"""{HEADER}
using T = {name}{lanes};
kernel void k(device int* o [[buffer(0)]], device const int* v [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {{
  T a = T({name}(v[2 * i])), b = T({name}(v[2 * i + 1]));
  T r[9] = {{extract_bits(a, 1, 3), extract_bits(a, 2, {BITS[name] - 2}), extract_bits(a, 3, 0),
            insert_bits(a, b, 2, 3), insert_bits(a, b, 1, 0), clz(a), ctz(a), T(abs(a)), T(!a)}};
  for (int j = 0; j < 9; ++j) o[9 * i + j] = int(r[j]{lane});
}}
"""
    values = [value for pair in zip(WORDS, INSERTED) for value in pair]
    out = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [0] * 45), ("i", values)],
        5,
        **OPTIONS,
    )[0]
    expected = [
        wrapped(result, "int")
        for value, insert in zip(WORDS, INSERTED)
        for result in expected_values(wrapped(value, name), wrapped(insert, name), name)
    ]
    assert out == expected


@pytest.mark.parametrize("name", ["uchar", "short2", "uint", "ulong"])
@pytest.mark.parametrize("target", TARGETS)
def test_a_type_alias_of_the_file_names_the_operand_type(tmp_path, target, name):
    lane = ".y" if name[-1] == "2" else ""
    scalar = name.rstrip("2")
    source = f"""{HEADER}
using T = {name};
struct Pair {{ T a; T b; }};
T same(T value) {{ return value; }}
kernel void k(device int* o [[buffer(0)]], device const int* v [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {{
  Pair p = {{T({scalar}(v[2 * i])), T({scalar}(v[2 * i + 1]))}};
  T a = p.a;
  thread const T& b = p.b;
  T r[9] = {{T(absdiff(a, b)), addsat(p.a, b), T(clz(b)), mulhi(same(a), p.b), reverse_bits(a),
            T(popcount(b)), rotate(i < 9 ? a : b, T(3)), median3(a, b, T(4)),
            extract_bits(i < 9 ? b : a, 1, 2)}};
  for (int j = 0; j < 9; ++j) o[9 * i + j] = int(r[j]{lane});
}}
"""
    bits = BITS[scalar]
    mask = (1 << bits) - 1
    limits = (0, mask) if name[0] == "u" else (-(1 << bits - 1), (1 << bits - 1) - 1)
    pairs = [(200, 7), (3, 100), (-7, 2), (0, 5)]
    expected = []
    for pair in pairs:
        a, b = (wrapped(value, scalar) for value in pair)
        word = a & mask
        expected += [
            wrapped(abs(a - b), scalar),
            min(max(a + b, limits[0]), limits[1]),
            bits - (b & mask).bit_length(),
            (a * b) >> bits,
            wrapped(int(f"{word:0{bits}b}"[::-1], 2), scalar),
            bin(b & mask).count("1"),
            wrapped(word << 3 | word >> (bits - 3), scalar),
            sorted((a, b, 4))[1],
            field(b, 1, 2, scalar),
        ]
    out = kernel_values(
        tmp_path,
        source,
        target,
        [("i", [0] * 36), ("i", [value for pair in pairs for value in pair])],
        4,
        **OPTIONS,
    )[0]
    assert out == [wrapped(value, "int") for value in expected]


def half(value):
    return struct.unpack("e", struct.pack("e", value))[0]


def next_half(value, towards):
    if math.isnan(value) or math.isnan(towards):
        return math.nan
    if value == towards:
        return towards
    bits = struct.unpack("H", struct.pack("e", value))[0]
    if value == 0:
        bits = 0x8001 if towards < 0 else 1
    else:
        bits += 1 if (value > 0) == (towards > value) else -1
    return struct.unpack("e", struct.pack("H", bits))[0]


HALVES = [0.0, -0.0, 1.0, -1.0, 0.7, -2.5, 2.0**-14, -(2.0**-14), 2.0**-24, -(2.0**-24)]
HALVES += [65504.0, -65504.0, math.inf, -math.inf, math.nan, 1023 * 2.0**-24, 2048.0]


@pytest.mark.parametrize("target", TARGETS)
def test_functions_of_half_operands(tmp_path, target):
    source = f"""{HEADER}
half same(half value) {{ return value; }}
kernel void k(device float* o [[buffer(0)]], device const float* v [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {{
  half a = half(v[i]), w;
  half3 many = half3(a, half(v[i]), 1.0h), whole;
  int e; int3 es;
  o[10 * i] = nextafter(a, half(1.0h));
  o[10 * i + 1] = nextafter(a, half(-INFINITY));
  o[10 * i + 2] = nextafter(many, half3(3.0h, 0.0h, 4.0h)).y;
  o[10 * i + 3] = modf(a, w);
  o[10 * i + 4] = w;
  o[10 * i + 5] = modf(many, whole).y + whole.z;
  o[10 * i + 6] = frexp(a, e);
  o[10 * i + 7] = isfinite(a) ? e : 0;
  o[10 * i + 8] = signbit(a) ? 1.0f : 0.0f;
  o[10 * i + 9] = frexp(many, es).z + float(es.z) + float(signbit(many).z) + 2.0f * float(isnormal(same(a)));
}}
"""
    out = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [0.0] * (10 * len(HALVES))), ("f", HALVES)],
        len(HALVES),
        **OPTIONS,
    )[0]
    for index, value in enumerate(map(half, HALVES)):
        got = out[10 * index : 10 * index + 10]
        if math.isinf(value):
            part, whole = math.copysign(0.0, value), value
        else:
            part, whole = math.modf(value)
        fraction, exponent = math.frexp(value)
        wanted = [next_half(value, 1.0), next_half(value, -math.inf)]
        wanted += [next_half(value, 0.0), part, whole, half(part + 1.0), fraction]
        wanted += [exponent if math.isfinite(value) else 0]
        if not math.isnan(value):
            wanted.append(float(math.copysign(1.0, value) < 0))
        for number, (result, correct) in enumerate(zip(got, wanted)):
            if math.isnan(correct):
                assert math.isnan(result), (value, number)
            else:
                assert struct.pack("f", result) == struct.pack("f", correct), (
                    value,
                    number,
                    result,
                    correct,
                )
        normal = math.isfinite(value) and abs(value) >= 2.0**-14
        assert got[9] == (3.5 if normal else 1.5)


@pytest.mark.parametrize("target", TARGETS)
def test_logical_operators_of_vectors(tmp_path, target):
    source = f"""{HEADER}
kernel void k(device float* o [[buffer(0)]], device const float* v [[buffer(1)]]) {{
  float3 a = float3(v[0], v[1], v[2]), b = float3(v[3], v[4], v[5]);
  int3 n = int3(a);
  float3 r[7] = {{float3(isordered(a, b)), float3(isunordered(a, b)), float3((a > b) && (b > 1.0f)),
                 float3(!(a > b || b > 1.0f)), float3((a > b) ^ (b > 1.0f)), float3(!(n != int3(b))),
                 float3(!((a > b) & (b > 1.0f)))}};
  for (int j = 0; j < 7; ++j) {{ o[3 * j] = r[j].x; o[3 * j + 1] = r[j].y; o[3 * j + 2] = r[j].z; }}
}}
"""
    left, right = [3.0, 1.5, 0.0], [2.0, 1.25, 5.0]
    out = kernel_values(
        tmp_path, source, target, [("f", [0.0] * 21), ("f", left + right)], 1, **OPTIONS
    )[0]
    above = [a > b for a, b in zip(left, right)]
    large = [b > 1.0 for b in right]
    expected = [True] * 3 + [False] * 3
    expected += [a and b for a, b in zip(above, large)]
    expected += [not (a or b) for a, b in zip(above, large)]
    expected += [a != b for a, b in zip(above, large)]
    expected += [int(a) == int(b) for a, b in zip(left, right)]
    expected += [not (a and b) for a, b in zip(above, large)]
    assert out == [float(value) for value in expected]


@pytest.mark.parametrize("name", ["float", "half"])
@pytest.mark.parametrize("target", TARGETS)
def test_lists_hold_the_results_of_functions(tmp_path, target, name):
    source = f"""{HEADER}
using V = {name}2;
kernel void k(device float* o [[buffer(0)]], device const float* v [[buffer(1)]]) {{
  V a = V(v[0], v[1]), b = V(v[2], v[3]);
  V r[8] = {{floor(a), fma(a, b, a), step(a, b), smoothstep(V(0), V(4), b), abs(a), trunc(b), fmod(b, V(1)), sqrt(b)}};
  int2 n[2] = {{abs(int2(a)), int2(b)}};
  for (int j = 0; j < 8; ++j) {{ o[2 * j] = r[j].x; o[2 * j + 1] = r[j].y; }}
  o[16] = n[0].x + n[0].y + n[1].x;
}}
"""
    out = kernel_values(
        tmp_path,
        source,
        target,
        [("f", [0.0] * 17), ("f", [-1.5, 2.5, 2.25, 0.25])],
        1,
        **OPTIONS,
    )[0]
    expected = [-2.0, 2.0, -4.875, 3.125, 1.0, 0.0, 0.59326171875, 0.01123046875]
    expected += [1.5, 2.5, 2.0, 0.0, 0.25, 0.25, 1.5, 0.5, 5.0]
    assert out == pytest.approx(expected, abs=1e-3)


def test_metal_output_keeps_its_own_bit_fields(tmp_path):
    path = tmp_path / "fields.metal"
    path.write_text(
        HEADER
        + "kernel void k(device ulong* v [[buffer(0)]], device ushort* s [[buffer(1)]]) {\n"
        "  v[0] = extract_bits(v[1], 1, 3); s[0] = insert_bits(s[1], s[2], 2, 3); }\n"
    )
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "extract_bits(v[1], uint(1), uint(3))" in code
    assert "insert_bits(s[1], s[2], uint(2), uint(3))" in code
