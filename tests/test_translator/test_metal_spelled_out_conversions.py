"""Conversions to types of two words, as templates write them, and ``T{}`` of every scalar: the values they compute."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T> T low(T x) { T z = T{}; return x - T(1) + z + T{2}; }
template <typename T> T none(T x) { return {}; }
template <typename T> struct Pair { T a; T b; T sum() const { T t{}; return a + b + t; } };
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  int x = o[i];
  o[i] = %s;
}
"""

VALUES = [
    # 255 + 1 wraps in eight bits, and 65535 + 1 in sixteen.
    ("int(low<unsigned char>(uchar(x + 250)))", 0),
    ("int(low<unsigned short>(ushort(x + 65530)))", 0),
    ("int(low<signed char>(char(x + 122)))", -128),
    ("int(low<unsigned int>(x)) + low<signed int>(x)", 12),
    ("low<short int>(x) + int(low<unsigned>(x))", 12),
    ("int(unsigned(x)) + x", 10),
    ("x + none<ushort>(ushort(x))", 5),
    ("Pair<signed char>{3, 4}.sum() + Pair<short>{}.sum()", 7),
    ("int(max(short{}, short(x))) + int(half{}) + uchar{}", 5),
    ("int(dot(float3(ushort3{}), float3(1))) + x", 5),
    ("int(dot(float3(ushort3{ushort(x), 2, 1}), float3(1, 2, 3)))", 12),
    ("int(ushort4{ushort2(x), 7}.z) + char2{-1, 2}.x", 6),
]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("value, expected", VALUES)
def test_the_conversion_gives_metals_value(tmp_path, target, value, expected):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % value)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    (written,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("i", [5])], 1)
    assert written == [expected]


@pytest.mark.parametrize("target", ["metal", "slang"])
def test_an_empty_list_of_a_narrow_type_is_a_zero(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % "x + ushort{} + low<signed char>(char(x))")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "({})" not in code and "signed char" not in code
