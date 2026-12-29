"""Constructors that initialize their members with braces or through another constructor."""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.constructor_bodies import constructor_body_start
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = textwrap.dedent("""\
    #include <metal_stdlib>
    using namespace metal;
    struct Box {
        float2 x;
        float2 y;
        Box(float a, float b) : x{a, b}, y{b, a} {}
        float area() const { return x.x * y.y; }
        float side() const { return x.y; }
    };
    kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
        Box box(o[i], 2.0f);
        o[i] = box.area() + box.side();
    }
    """)


@pytest.mark.parametrize("backend", ["metal", "cgl"])
def test_methods_after_a_braced_initializer_are_kept(tmp_path, backend):
    path = tmp_path / "kernel.metal"
    path.write_text(SOURCE, encoding="utf-8")

    output = crosstl.translate(str(path), backend=backend, format_output=False)

    assert "x.x * " in output
    assert "area" in output and "side" in output


@pytest.mark.parametrize(
    "text, body",
    [
        ("Box(float a) : x{a, a} {}", "{}"),
        ("Box(float a) : x{a}, y(a), z{ {a} } { z = x; }", "{ z = x; }"),
        ("Box(float a) : x(a) { x = {}; }", "{ x = {}; }"),
        ("Box(float a) { x = a; }", "{ x = a; }"),
        ("float area() const { return x; }", "{ return x; }"),
    ],
)
def test_body_start(text, body):
    start = constructor_body_start(MetalPreprocessor(), text, 0, text.index("{"))

    assert text[start:] == body


DELEGATING = """
#include <metal_stdlib>
using namespace metal;
struct Range {
    float lo;
    float hi;
    float step;
    Range(float a, float b, float s) : lo(a), hi(b), step(s) {}
    Range(float a, float b) : Range(a, b, 0.5f) { hi += 1.0f; }
    Range(float a) : Range(a, a * 2.0f) {}
    Range() : Range(1.0f) {}
};
kernel void main0(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    Range a(in[0], in[1], 2.0f);
    Range b(in[0], in[1]);
    Range c(in[0]);
    Range d;
    out[0] = a.lo + a.hi + a.step;
    out[1] = b.hi + b.step;
    out[2] = c.hi;
    out[3] = d.lo + d.hi * 10.0f;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_constructor_that_calls_another_one(tmp_path, target):
    buffers = [("f", [5, 6]), ("f", [0] * 4)]
    values = kernel_values(tmp_path, DELEGATING, target, buffers, 1)

    assert values[1] == [13, 7.5, 11, 31]
