"""Metal's ``constexpr`` functions where a constant is needed: array sizes, template arguments, loop bounds, labels."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

SOURCE = """#include <metal_stdlib>
using namespace metal;
constexpr int half_of(int n) { return n / 2; }
constexpr int log2i(int n) { return n <= 1 ? 0 : 1 + log2i(n / 2); }
constexpr uint power(uint b, uint e) { return e == 0 ? 1u : b * power(b, e - 1); }
constexpr uint reversed(uint v, int bits) {
  uint r = 0;
  for (int i = 0; i < bits; i++) { r = (r << 1) | (v & 1); v >>= 1; }
  return r;
}
constexpr bool wide(int n) { return n > 4; }
template <int A, int B> constexpr int blocks() { return (A + B - 1) / B; }
template <typename T> constexpr int per_line() { return 64 / sizeof(T); }
template <int N> float total(thread const float* x) {
  float s = 0;
  for (int i = 0; i < N; i++) s += x[i];
  return s;
}
template <int N, int L = log2i(N)> int depth() { if constexpr (log2i(N) > 3) return 100 + L; return L; }
template <int N> struct Fft {
  static constexpr constant int stages = log2i(N);
  float d[N];
  int run() { return stages; }
};
struct Row { float v[log2i(8)]; int n; };
constant uint big = power(3, 4);
constexpr constant uint bigger = power(2, 4) + big;
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  %s
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "body, expected",
    [
        (
            "float t[half_of(8)]; for (int j = 0; j < half_of(8); j++) t[j] = j; o[i] = t[3];",
            3.0,
        ),
        ("float t[blocks<8, 3>()]; t[2] = 7; o[i] = t[2];", 7.0),
        ("float t[per_line<float>()]; t[15] = 6; o[i] = t[15];", 6.0),
        ("array<float, max(2, log2i(8))> t; t[2] = 4; o[i] = t[2];", 4.0),
        (
            "Row r; for (int j = 0; j < log2i(8); j++) r.v[j] = j; o[i] = total<log2i(8)>(r.v);",
            3.0,
        ),
        ("o[i] = depth<8>() + depth<16>();", 107.0),
        ("Fft<16> f; f.d[15] = 1; o[i] = f.run() + f.d[15];", 5.0),
        ("o[i] = big + bigger;", 178.0),
        ("o[i] = reversed(6, 4) + power(5, 2);", 31.0),
        ("if constexpr (wide(8)) { o[i] = 1; } else { o[i] = 2; }", 1.0),
        (
            "switch (int(o[i])) { case log2i(32): o[i] = 9; break; default: o[i] = 0; }",
            9.0,
        ),
        ('static_assert(log2i(8) == 3, "stages"); o[i] = int(wide(log2i(256)));', 1.0),
    ],
)
def test_the_value_is_known_while_translating(tmp_path, target, body, expected):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % body)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    (written,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("f", [5.0])], 1)
    assert written == [expected]


def test_a_groupshared_array_has_the_computed_size(tmp_path):
    path = tmp_path / "k.metal"
    path.write_text(
        SOURCE % "threadgroup float t[power(2, 3)]; t[i % 8] = o[i]; o[i] = t[i % 8];"
    )
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    assert "[8];" in code and "power" not in code


@pytest.mark.parametrize("target", ["metal", "vulkan", "wgsl"])
def test_recursion_on_a_value_of_the_run_is_refused(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE % "o[i] = log2i(int(i));")
    with pytest.raises(ValueError, match="recursi"):
        crosstl.translate(str(path), backend=target, format_output=False)


SHADER = """shader m {
  int log2i(int n) { return n <= 1 ? 0 : 1 + log2i(n / 2); }
  compute { layout(local_size_x = 1) in;
    void main(@buffer(0) RWStructuredBuffer<float> o) {
      float t[4]; for (int i = 0; i < log2i(16); i++) { t[i] = float(i); }
      o[0] = t[log2i(8)] + float(log2i(4)); } } }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_crossgl_recursion_on_numbers_becomes_the_number(tmp_path, target):
    path = tmp_path / "k.cgl"
    path.write_text(SHADER)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "log2i" not in code
    (written,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("f", [0.0])], 1)
    assert written == [5.0]


DECLARED = """#include <metal_stdlib>
using namespace metal;
constexpr int lanes();
constexpr int steps();
template <int B> constexpr int pack() { return B == 3 ? 8 : 32 / B; }
// In this case the functions below are definitions, which no value replaces.
constexpr int lanes() { return 3 > 2 ? 4 : 5; }
constexpr int steps() { int n = 0; while (n < 3) n += 2; return n; }
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  /* if constexpr (lanes() > 3) */
  int kind = int(o[0]);
  switch (kind) { case lanes() > 3 ? 5 : lanes(): kind = pack<3>(); break; case steps(): kind = 1; }
  o[0] = kind + 10 * steps();
}
"""


@pytest.mark.parametrize("target", ["metal", *VALUE_TARGETS])
def test_a_function_keeps_its_definition_behind_a_comment(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(DECLARED)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "metal":
        assert "int lanes()" in code
        return
    (written,) = run_code(tmp_path, VALUE_TARGETS[target], code, [("f", [5.0])], 1)
    assert written == [48.0]
