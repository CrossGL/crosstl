"""Enumerators whose values take conversions, constants and functions to compute, and the ones that follow them."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

FORMS = """#include <metal_stdlib>
using namespace metal;
constant int kLanes = 3;
constexpr int twice(int v) { return 2 * v; }
enum class Kind : uint8_t { A, B, Count };
enum class Wide : uint { X = 7, Y };
enum Plain { P = 5 };
enum%s Slot%s {
  Product = int(Kind::Count) * int(Wide::X) + 1, Next,
  Sum = (int)Kind::B + kLanes, Cast = static_cast<int>(Wide::Y), Choice = kLanes > 2 ? 40 : 50,
  Call = twice(4), Size = sizeof(float4), Narrow = uint8_t(300), Behind, Other = P
};
kernel void run(device uint* o [[buffer(0)]], constant uint& n [[buffer(1)]]) {
  o[0] = uint(Slot::Product); o[1] = uint(Slot::Next); o[2] = uint(Slot::Sum); o[3] = uint(Slot::Cast);
  o[4] = uint(Slot::Choice); o[5] = uint(Slot::Call); o[6] = uint(Slot::Size); o[7] = uint(Slot::Narrow);
  o[8] = uint(Slot::Behind); o[9] = uint(Slot::Other) + n;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "kind, underlying", [(" class", " : uint"), (" class", ""), ("", " : ushort")]
)
def test_enumerators_have_the_values_that_metal_computes(
    tmp_path, target, kind, underlying
):
    values = kernel_values(
        tmp_path,
        FORMS % (kind, underlying),
        target,
        [("I", [0] * 10), ("I", [1])],
        1,
    )
    assert list(values[0]) == [15, 16, 4, 8, 40, 8, 16, 44, 45, 6]


OTHERS = """#include <metal_stdlib>
using namespace metal;
enum Habitat : uint8_t { Sand, Grass, HabitatCount };
enum class Part : uint { slope, texture, Count };
enum class Whole : uint { scale = int(Part::Count) * HabitatCount + 1, strength };
enum Offsets { First = int(Part::Count), Second };
kernel void run(device uint* o [[buffer(0)]], constant uint& n [[buffer(1)]]) {
  o[0] = uint(Whole::scale); o[1] = uint(Whole::strength); o[2] = First; o[3] = Second + n;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_enumerator_counts_those_of_another_enumeration(tmp_path, target):
    values = kernel_values(tmp_path, OTHERS, target, [("I", [0] * 4), ("I", [1])], 1)
    assert list(values[0]) == [5, 6, 2, 4]


def test_an_enumerator_behind_a_specialization_constant_is_one_more(tmp_path):
    source = tmp_path / "choice.cgl"
    source.write_text(
        "shader main {\n"
        "    @constant_id(0) const int kBase = 4;\n"
        "    enum Mode { First = kBase, Second, Third };\n"
        "    compute {\n"
        "        layout(local_size_x = 1) in;\n"
        "        void main(RWStructuredBuffer<int> o @buffer(0)) {\n"
        "            o[0] = Mode::First; o[1] = Mode::Second; o[2] = Mode::Third;\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    text = crosstl.translate(str(source), "opengl", format_output=False)
    assert "Mode_Second = (Mode_First + 1);" in text
    assert "Mode_Third = (Mode_Second + 1);" in text
