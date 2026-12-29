"""Program constants of 8- and 16-bit integers hold the value of their type, in the form of a constant."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
constant uchar wrapped = 300;
constant uchar converted = uchar(300);
constant short product = 200 * 300;
constant short sum = short(wrapped) - 7;
constant char negative = -3;
constant char byte = char(200);
constant ushort all = ushort(-1);
constant uchar2 pair = uchar2(260, 7);
constant char table[3] = {char(130), -1, char(converted)};
enum Habitat : uchar { Sand, Grass, Rock, Snow, Count };
enum class Step : short { Back = -4, On = 9 };
constant float weights[Count] = {1.0f, 2.0f, 4.0f, 8.0f};
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float t[Count];
    t[Snow] = weights[Snow] + float(i);
    o[0] = wrapped;
    o[1] = converted;
    o[2] = product;
    o[3] = sum;
    o[4] = negative;
    o[5] = byte;
    o[6] = all;
    o[7] = pair.x + pair.y;
    o[8] = table[i];
    o[9] = table[i + 1];
    o[10] = table[i + 2];
    o[11] = int(t[Snow]) + int(weights[Rock]);
    o[12] = int(Step::Back) + int(Step::On);
}
"""
VALUES = [44, 44, -5536, 37, -3, -56, 65535, 11, -126, -1, 44, 12, 5]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_constants_hold_the_value_of_their_type(tmp_path, target):
    (written,) = kernel_values(tmp_path, SOURCE, target, [("i", [99] * len(VALUES))], 1)
    assert written == VALUES


@pytest.mark.parametrize("target", ["directx", "opengl", "wgsl", "slang", "metal"])
def test_enumerators_keep_their_names(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), target, format_output=False)
    assert re.search(r"\bt\[Habitat_Snow\]", code), code


@pytest.mark.parametrize(
    "target, forms",
    [
        ("directx", ["uint wrapped = 44u;", "int negative = int(-3);"]),
        ("opengl", ["uint converted = 44u;", "int byte_ = (-56);"]),
        ("wgsl", ["wrapped: i32 = 44;", "negative: i32 = -3;"]),
    ],
)
def test_literals_are_plain_numbers(tmp_path, target, forms):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), target, format_output=False)
    for form in forms:
        assert form in code or form.replace("byte_", "byte") in code, code
