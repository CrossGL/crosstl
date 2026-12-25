"""Arguments of Metal function templates that a call leaves to its operands (issue 1479)."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

# A default argument with braces, ``= {}``, stands in front of the braces of the body.
TAGS = HEADER + """
template<bool A, bool B, bool C> struct Align {};
template<bool A, bool B, bool C>
uint evaluate(uint value, Align<A, B, C> tag = {}) {
    (void)tag;
    return value + (A ? 1u : 0u) + (B ? 2u : 0u) + (C ? 4u : 0u);
}
kernel void probe(device const uint* values [[buffer(0)]], device uint* results [[buffer(1)]]) {
    results[0] = evaluate(values[0], Align<true, false, true>{});
    Align<false, true, true> tag{};
    results[1] = evaluate(values[1], tag);
    results[2] = evaluate<true, true, false>(values[2]);
}
"""

# The operand's type is written with an alias that only the kernel knows.
ALIASES = HEADER + """
struct Wrapper { uint payload; };
template<typename T> uint consume(T value) { return value.payload + uint(sizeof(T)); }
template<typename T> T same(T value) { return value; }
kernel void probe(device const uint* values [[buffer(0)]], device uint* results [[buffer(1)]]) {
    using Value = Wrapper;
    typedef float real;
    results[0] = consume(*(device const Value*)(&values[1]));
    results[1] = uint(same(real(values[0])) / 4.0f * 8.0f);
    results[2] = uint(same((real)values[2]) + same(static_cast<real>(1.5f)));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "source, results", ((TAGS, [15, 26, 33]), (ALIASES, [24, 20, 31]))
)
def test_a_call_gives_its_template_arguments(tmp_path, target, source, results):
    buffers = [("I", [10, 20, 30]), ("I", [0, 0, 0])]
    _values, written = kernel_values(tmp_path, source, target, buffers, 1)
    assert written == results


@pytest.mark.parametrize("target", ("metal", "cuda", "rust"))
@pytest.mark.parametrize("source", (TAGS, ALIASES))
def test_no_template_parameter_is_left(tmp_path, target, source):
    path = tmp_path / "deduce.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "template" not in code and "real" not in code and "Value " not in code
