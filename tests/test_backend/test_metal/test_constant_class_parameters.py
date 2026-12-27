"""Parameters whose type is a constant, `Int<4> stride`, are read as the value that the type names."""

import re

import pytest

import crosstl

PRELUDE = """#include <metal_stdlib>
using namespace metal;
template <{head} T, T v> struct {name} {{
  static constexpr constant T value = v;
  using value_type = T;
  METAL_FUNC constexpr operator value_type() const {suffix} {{ return value; }}
}};
template <int v> using Int = {name}<int, v>;
"""
LOAD = """
template <typename T> struct Frag {
  template <typename S, typename X, typename Y>
  METAL_FUNC static constexpr void load(thread T& d, S src, X step_x, Y step_y) {
    src += 2 * step_x + 3 * step_y;
    for (short i = 0; i < 2; i++) { src += step_y; d += src[0]; }
    src -= (step_y);
    d += src[step_x] + T(step_y);
  }
};
kernel void k(const device float* a [[buffer(0)]], device float* o [[buffer(1)]], constant int& n [[buffer(2)]]) {
  float d = 0;
  Frag<float>::load(d, a, n, Int<1>{});
  Frag<float>::load(d, a, Int<4>{}, Int<-3>{});
  o[0] = d;
}
"""


def translate(tmp_path, source, backend="metal"):
    path = tmp_path / "program.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "head, name, suffix",
    [
        ("typename", "integral_constant", "thread noexcept"),
        ("class", "fixed_number", ""),
    ],
)
def test_offsets_subscripts_and_casts_read_the_value(tmp_path, head, name, suffix):
    prelude = PRELUDE.format(head=head, name=name, suffix=suffix)
    code = translate(tmp_path, prelude + LOAD)
    # The sum of two products of integers may name its type.
    offsets = re.sub(r"\bint\(([^()]*)\)", r"\1", code)
    assert "src += 2 * step_x + 3 * 1;" in offsets
    assert "src += 2 * 4 + 3 * -3;" in offsets
    assert "src += -3;" in code
    assert "src[4]" in code
    assert "float(-3)" in code
    # The structures of 4 and -3 have their own names.
    assert "integral_constant_int_negative_3 step_y" in code.replace(
        "fixed_number", "integral_constant"
    )


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "slang"])
def test_other_targets_compute_with_the_value(tmp_path, target):
    prelude = PRELUDE.format(head="typename", name="integral_constant", suffix="")
    assert translate(tmp_path, prelude + LOAD, target)


def test_a_local_that_hides_the_parameter_keeps_its_own_value(tmp_path):
    prelude = PRELUDE.format(head="typename", name="integral_constant", suffix="")
    code = translate(
        tmp_path,
        prelude + """
int twice(Int<4> step, int n) { { int step = n; n = 2 * step; } return n; }
kernel void k(device int* o [[buffer(0)]]) { o[0] = twice(Int<4>{}, o[1]); }
""",
    )
    assert "n = 2 * step;" in code
