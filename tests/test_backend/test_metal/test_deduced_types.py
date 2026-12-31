"""Metal functions, variables and template arguments whose types ``auto`` and ``decltype`` leave to the compiler."""

import re

import pytest

import crosstl
from crosstl.backend.Metal import deduced_types
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

ROWS = """#include <metal_stdlib>
using namespace metal;
template <typename T, int N> struct Row {
  using element = T;
  T v[N];
  thread T& at(int j) { return v[j]; }
  T sum() const { return v[0] + v[1]; }
};
template <typename A, typename B> A as_type_of(B value) {
  static_assert(is_same_v<A, float> || is_same_v<A, int>, "An element of a row.");
  return A(value);
}
"""

# A captured variable, one that the lambda hides, and the tag of the call.
LAMBDA = ROWS + """
kernel void run(device float* d [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Row<float, 2> total; Row<int, 2> counts; auto scale = d[i];
  auto step = [&](int j, auto twice) {
    if constexpr (decltype(twice)::value) counts.at(j) = 2; else counts.at(j) = 1;
    total.at(j) = as_type_of<typename decltype(total)::element>(counts.at(j)) * decltype(scale)(3);
    { Row<int, 2> total; total.at(j) = as_type_of<typename decltype(total)::element>(scale); counts.at(j) = total.at(j); }
  };
  step(0, true_type{}); step(1, metal::false_type{});
  d[i] = total.at(0) * 1000 + total.at(1) * 100 + counts.at(0) + counts.at(1);
}
"""

RESULTS = ROWS + """
template <typename T, short Size, bool Doubled> METAL_FUNC auto load(const device T* in, const int count) {
  constexpr short N = Size / 8;
  Row<T, N> row;
  for (short j = 0; j < N; j++) row.at(j) = in[j];
  if (count < 0) return row;
  if constexpr (Doubled) { for (short j = 0; j < N; j++) row.at(j) *= 2; }
  return row;
}
auto half_of(float value) { return value * 0.5f; }
auto quarter_of(float value) { return half_of(half_of(value)); }
auto clear(thread float& value) { value = 0; }
kernel void run(device float* d [[buffer(0)]], const device float* in [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  Row<float, 2> plain;
  plain = load<float, 16, false>(in, 2);
  auto doubled = load<float, 16, true>(in, 2);
  doubled.at(1) += 1;
  float unused = 5; clear(unused);
  d[i] = plain.sum() * 100 + doubled.at(0) + doubled.at(1) + quarter_of(2.0f) + unused;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "shader.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_the_type_of_a_variable_can_be_a_template_argument(tmp_path):
    output = re.sub(r"\s+", " ", _translate(tmp_path, LAMBDA, "metal"))
    assert "decltype" not in output
    assert re.search(r"inline float as_type_of\w*float\w*\(int value\)", output)
    assert re.search(r"inline int as_type_of\w*int\w*\(float value\)", output)
    assert "* float(3)" in output


def test_results_get_the_type_of_the_returned_value(tmp_path):
    output = _translate(tmp_path, RESULTS, "metal")
    assert "auto" not in output
    assert re.search(r"Row_float_2 load_float_16_false\(", output)
    assert re.search(r"float quarter_of\(float value\)", output)
    assert re.search(r"void clear\(thread float& value\)", output)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values(tmp_path, target):
    written = kernel_values(tmp_path, LAMBDA, target, [("f", [4.0])], 1)
    assert [*written[0]] == [6308.0]
    buffers = [("f", [0.0]), ("f", [1.0, 2.0])]
    written = kernel_values(tmp_path, RESULTS, target, buffers, 1)
    assert [*written[0]] == [307.5]


LAMBDA_SCOPES = """#include <metal_stdlib>
using namespace metal;
template <typename T> uint width(uint x) { return x + sizeof(T); }
kernel void run(device uint* out [[buffer(0)]]) {
    ushort v = 1;
    auto by_copy = [v = 2u](uint n) -> uint { return width<decltype(v)>(n) + v; };
    auto by_parameter = [&](uint v) -> uint { return width<decltype(v)>(v); };
    auto by_reference = [&](uint n) -> uint { return width<decltype(v)>(n); };
    out[0] = by_copy(3u);
    out[1] = by_parameter(3u);
    out[2] = by_reference(3u);
}
"""


def test_each_lambda_resolves_decltype_in_its_own_scope(tmp_path):
    output = _translate(tmp_path, LAMBDA_SCOPES, "metal")
    assert "decltype" not in output
    assert "return width_uint(n) + v;" in output
    assert "return width_uint(v);" in output
    assert "return width_ushort(n);" in output


def test_a_copied_value_and_a_parameter_hide_the_enclosing_declaration(tmp_path):
    [written] = kernel_values(tmp_path, LAMBDA_SCOPES, "vulkan", [("I", [0, 0, 0])], 1)
    assert list(written) == [9, 7, 5]


UNRELATED = """#include <metal_stdlib>
using namespace metal;
struct Range { int first; int last; int count() const { return last - first; } };
Range range_from(int first) { return Range{first, first + 4}; }
kernel void counts(device int* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  auto range = range_from(3);
  out[i] = range.count();
}
kernel void clears(device int* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  int unrelated = 0;
  auto size = short2(short(i), 4);
  if (size.x < size.y) out[i] = unrelated;
}
"""


def test_only_functions_that_need_a_type_are_read(monkeypatch):
    """A library of a thousand kernels has one such ``auto``, and most ask nothing."""
    from crosstl.backend.Metal.preprocessor import MetalPreprocessor

    unread, asked = [], []
    context = MetalPreprocessor._reachability_type_context
    infer = MetalPreprocessor._infer_argument_type

    def reachability_type_context(self, code, excluded_spans, *arguments):
        unread.append("".join(code[start:end] for start, end in excluded_spans))
        return context(self, code, excluded_spans, *arguments)

    def infer_argument_type(self, expression, *arguments, **options):
        asked.append(expression)
        return infer(self, expression, *arguments, **options)

    monkeypatch.setattr(
        MetalPreprocessor, "_reachability_type_context", reachability_type_context
    )
    monkeypatch.setattr(MetalPreprocessor, "_infer_argument_type", infer_argument_type)
    written = deduced_types.write_deduced_types(MetalPreprocessor(), UNRELATED)

    assert "Range range = range_from(3);" in written
    assert "auto size = short2(short(i), 4);" in written
    assert len(unread) == 1 and "int unrelated = 0;" in unread[0]
    assert "short2" not in "".join(asked)
