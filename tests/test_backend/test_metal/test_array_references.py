"""References to arrays declared in a function, ``thread T (&row)[N] = m[i];``, and names that only look like templates."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

FACTOR = HEADER + """
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true> T twice(T a) { return a + a; }
template <typename T, enable_if_t<!is_floating_point_v<T>, bool> = true> T twice(T a) { return a * 2; }
template <typename T>
inline int factor(threadgroup T (&tile)[4][3], threadgroup T (&col)[4], uint n) {
  for (uint i = 0; i < n; i++) { col[i] = twice(tile[i][0]); }
  return int(n);
}
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_threadgroup]]) {
  threadgroup float blocks[2][4][3];
  threadgroup float cols[4];
  threadgroup float(&block)[4][3] = blocks[i & 1];
  block[1][0] = 3.0f;
  int f = factor(block, cols, 4);
  o[i] = cols[i] + f;
}
"""

ROWS = HEADER + """
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float m[2][3] = {{1, 2, 3}, {4, 5, 6}};
  thread float (&row)[3] = m[i & 1];
  const thread float (&fixed)[3] = m[1];
  row[1] = 7.0f;
  o[i] = m[i & 1][1] + fixed[2];
}
"""


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "references.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path), backend, source_backend="metal", format_output=False
    )


def test_metal_output_writes_the_declarator_of_a_reference_to_an_array(tmp_path):
    output = _translate(tmp_path, ROWS)

    assert "thread float (&row)[3] = m[i & 1];" in output
    assert "const thread float (&fixed)[3] = m[1];" in output


@pytest.mark.parametrize("backend", ("directx", "opengl", "vulkan", "wgsl"))
def test_other_targets_write_through_a_reference_to_an_array(tmp_path, backend):
    output = _translate(tmp_path, ROWS, backend)

    assert "row" not in output.replace("arrow", "")


def test_a_reference_to_an_array_is_an_argument_of_a_function_template(tmp_path):
    output = _translate(tmp_path, FACTOR)

    assert "threadgroup float (&block)[4][3] = blocks[i & 1];" in output
    assert re.search(r"\bint factor_float\w*\(threadgroup float tile\[4\]\[3\]", output)
    # Only the overload for floating point numbers belongs to the program.
    assert "a + a" in output
    assert "a * 2" not in output


def test_a_member_of_numeric_limits_is_not_a_function_template(tmp_path):
    source = """#include <metal_stdlib>
namespace lib { namespace metal {
template <typename T>
::metal::enable_if_t<::metal::is_floating_point_v<T>, T> min(T a, T b) {
  return ::metal::isunordered(a, b) ? NAN : ::metal::min(a, b);
}
} }
using namespace metal;
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  o[i] = numeric_limits<float>::min() * o[i];
}
"""
    assert "isunordered" not in _translate(tmp_path, source)


def test_a_library_call_does_not_keep_a_template_of_another_namespace(tmp_path):
    source = """#include <metal_stdlib>
namespace lib { namespace metal {
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline T simd_max(T val) {
  if (::metal::simd_any(::metal::isnan(val))) { return ::metal::numeric_limits<T>::quiet_NaN(); }
  return ::metal::simd_max(val);
}
template <typename T, ::metal::enable_if_t<::metal::is_integral_v<T>, bool> = true>
inline T simd_max(T val) { return ::metal::simd_max(val); }
} }
using namespace metal;
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float v = o[i];
  o[i] = simd_max(v);
}
"""
    output = _translate(tmp_path, source)

    assert "o[i] = simd_max(v);" in output
    assert "isnan" not in output


def test_a_structure_with_an_alignment_is_an_array_element(tmp_path):
    source = HEADER + """
struct alignas(1) small { uchar v; small() = default; small(float f) : v(uchar(f)) {} operator float() const { return float(v); } };
struct same { template <typename T> inline T operator()(const T x) { return x; } };
template <typename T, typename F> void run(device T* o, const device T* in, uint i) {
  F f;
  array<T, 4> t;
  for (int j = 0; j < 4; j++) t[j] = in[i + j];
  for (int j = 0; j < 4; j++) o[i + j] = f(t[j]);
}
template <typename T, typename F>
[[kernel]] void k(device T* o [[buffer(0)]], const device T* in [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  run<T, F>(o, in, i * 4);
}
template [[host_name("copy")]] [[kernel]] void k<small, same>(device small*, const device small*, uint);
"""
    output = _translate(tmp_path, source)

    assert re.search(r"\bsmall same__operator_call\w*small\w*\(", output), output
