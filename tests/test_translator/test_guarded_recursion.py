"""Mutual recursion that the guards of its calls end is unrolled for targets that forbid recursion."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.call_graph import RecursionUnsupportedError

TARGETS = ["metal", "vulkan", "wgsl", "slang"]


def program(first, second, call="first(data[i]) + second(data[i])"):
    return f"""
shader guarded {{
    RWStructuredBuffer<float> data @buffer(0);
    {first}
    {second}
    compute {{
        void main(uint3 id @gl_GlobalInvocationID) {{ uint i = id.x; data[i] = {call}; }}
    }}
}}
"""


FIRST = """
    float first(float x) {
        if (x >= 12.0) { return exp(second(x)); }
        return x * 2.0;
    }
"""
SECOND = """
    float second(float x) {
        float rc = 0.0;
        const float size = abs(float(x));
        if (size < 12.0) { rc = log(first(size)); } else { float wide = size * 3.0; rc = wide; }
        return rc;
    }
"""


def translate(tmp_path, source, backend="metal"):
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def body_of(output, name):
    text = output[re.search(rf"\b{name}\([^;]*?\)[^;{{]*{{", output).end() :]
    return text[: text.index("\n}")]


@pytest.mark.parametrize("target", TARGETS)
def test_a_call_whose_guard_rules_out_the_call_back(tmp_path, target):
    output = translate(tmp_path, program(FIRST, SECOND), target)
    if target != "vulkan":
        assert "exp(second_guarded(" in body_of(output, "first")
        assert "first(" not in body_of(output, "second_guarded")
        # Other callers keep the whole function.
        assert "first(" in body_of(output, "second")


@pytest.mark.parametrize(
    "guard, decided",
    [
        ("x > 12.0", True),
        ("12.0 <= x", True),
        ("x < -12.0", True),
        ("x >= 11.5", False),
        ("x >= 100.0 && x < 200.0", True),
        ("x >= 12.0 || x < 1.0", False),
        ("x != 3.0", False),
        ("!(x < 12.0)", False),
        # `half` rounds 12.0001 to 12.0, so the bound is not used.
        ("x >= 12.0001", False),
    ],
)
def test_what_a_guard_proves(tmp_path, guard, decided):
    source = program(FIRST.replace("x >= 12.0", guard), SECOND)
    if decided:
        assert "second_guarded(" in translate(tmp_path, source)
    else:
        with pytest.raises(RecursionUnsupportedError):
            translate(tmp_path, source)


@pytest.mark.parametrize(
    "first, second",
    [
        # The guarded value changes before the call.
        (FIRST.replace("return exp", "x = x - 20.0; return exp"), SECOND),
        # The call passes another value.
        (FIRST.replace("second(x)", "second(x - 20.0)"), SECOND),
        # The callee changes its parameter before it tests it.
        (FIRST, SECOND.replace("float rc = 0.0;", "float rc = 0.0; x = x - 20.0;")),
        # A NaN fails `x < 12.0`, so `else` does not prove `x >= 12.0`.
        (
            """
    float first(float x) {
        if (x < 12.0) { return x * 2.0; } else { return exp(second(x)); }
    }
""",
            SECOND,
        ),
        # The callee calls back in the branch that is taken.
        (FIRST, SECOND.replace("size < 12.0", "size >= 12.0")),
    ],
    ids=["written", "other-value", "written-in-callee", "else", "taken"],
)
def test_a_cycle_no_guard_ends_is_refused(tmp_path, first, second):
    with pytest.raises(RecursionUnsupportedError, match="first"):
        translate(tmp_path, program(first, second))


def test_a_copy_does_not_take_the_name_of_a_function(tmp_path):
    taken = "float second_guarded(float x) { return x; }"
    output = translate(
        tmp_path, program(FIRST, taken + SECOND, "first(data[i]) + second_guarded(1.0)")
    )
    assert "exp(second_guarded_(x))" in output


def test_a_metal_function_template_declared_before_its_callee(tmp_path):
    path = tmp_path / "gamma.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
template <typename T> inline float log_size(const T);
template <typename T> inline float size(const T x) {
  if (x >= 12.0) { return ::metal::exp(log_size(x)); }
  return x * 2.0f;
}
template <typename T> inline float log_size(const T x) {
  const auto wide = ::metal::abs(static_cast<float>(x));
  if (wide < 12.0) { return ::metal::log(size(wide)); }
  return wide * ::metal::sinpi(wide);
}
kernel void k(device float* a [[buffer(0)]], device half* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  a[i] = size(a[i]) + size(b[i]) + log_size(a[i]);
}
""")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "exp(log_size_guarded_float(x))" in output
    assert "exp(log_size_guarded_float16(x))" in output


NEGATED = """
    float first(float x) {
        if (x < 0.0) { return -first(-x); }
        return sqrt(x);
    }
"""


@pytest.mark.parametrize("target", [*TARGETS, "directx", "opengl"])
def test_a_function_that_calls_itself_with_the_sign_turned(tmp_path, target):
    output = translate(tmp_path, program(NEGATED, "", "first(data[i])"), target)
    if target != "vulkan":
        assert "sqrt(x)" in body_of(output, "first_guarded")
        assert "first" not in body_of(output, "first_guarded")
        assert "first_guarded(" in body_of(output, "first")


@pytest.mark.parametrize("guard", ["x < 1.0", "x != 0.0"], ids=["partly", "unknown"])
def test_a_turned_sign_that_does_not_end_the_recursion_is_refused(tmp_path, guard):
    source = program(NEGATED.replace("x < 0.0", guard), "", "first(data[i])")
    with pytest.raises(RecursionUnsupportedError):
        translate(tmp_path, source)


def test_a_constrained_metal_function_that_calls_itself_with_the_sign_turned(tmp_path):
    path = tmp_path / "odd.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
inline float odd(T x) {
  if (x < T(0.0)) { return -odd(-x); }
  return sqrt(x);
}
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = odd(a[i]); }
""")
    output = crosstl.translate(str(path), backend="metal", format_output=False)
    assert "return -odd_float_guarded(-x);" in output


def test_branches_that_reuse_a_name_do_not_keep_the_recursion(tmp_path):
    body = "if (x < 5.0) { float z = x * x; return z; } float w = 1.0; if (x < 9.0) { float z = w; return z; } return w;"
    source = program(NEGATED.replace("return sqrt(x);", body), "", "first(data[i])")
    output = translate(tmp_path, source)
    assert "return -first_guarded(-x);" in output
