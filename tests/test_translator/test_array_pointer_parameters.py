"""Metal helpers whose parameter is written as an array, which is a pointer in C."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

SOURCE = """
#include <metal_stdlib>
using namespace metal;
constexpr constant unsigned N = 4;
struct S { int a[4]; int b; };
int inner(thread int v[N], uint n) { int r = 0; for (uint i = 0; i < n; i++) { r = r * 10 + v[i]; } return r; }
int outer(thread int v[N], uint n) { v[0] += 1; return inner(v, n); }
int shared(threadgroup int v[N], uint n) { return v[0] + v[1] * int(n); }
template <typename T> int last(thread T v[N]) { return v[3]; }
template <typename T> int whole(thread T v[N]) { v[0] += 1; return v[0]; }
kernel void run(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]],
                uint lid [[thread_position_in_threadgroup]]) {
  int pos[8] = {1, 2, 3, 4, 5, 6, 7, 8};
  int same[4] = {6, 7, 8, 9};
  threadgroup int t[8];
  t[lid] = 3; t[2] = 5; t[3] = 6;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  S s = {{1, 1, 2, 2}, 3};
  thread int* p = pos + 1;
  int out[5];
  out[0] = outer(&pos[2], 3u);
  out[1] = outer(p, 2u);
  out[2] = outer(pos + 4, 2u);
  out[2] += outer(&s.a[1], 2u);
  out[2] += outer(s.a, 2u);
  out[3] = shared(&t[2], 10u) + last<int>(pos) + pos[2];
  out[4] = whole<int>(same); out[4] = out[4] * 10 + same[0];
  for (uint k = 0; k < 5; k++) { o[i * 5 + k] = out[k]; }
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_an_array_parameter_takes_the_address_of_an_element(tmp_path, target):
    values = kernel_values(tmp_path, SOURCE, target, [("i", [0] * 10)], 2)
    # As a C++ compiler computes them.
    assert values == [[445, 34, 110, 73, 77] * 2]


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo"])
def test_only_the_parameters_given_a_pointer_change(tmp_path, target):
    path = tmp_path / "program.metal"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    heads = {
        name: next(line for line in code.splitlines() if f" {name}(" in line)
        for name in ("inner", "outer", "shared", "last_int", "whole_int")
    }
    pointers = {name for name in heads if "int* v" in heads[name]}
    if target == "mojo":
        pointers = {name for name in heads if "v: UnsafePointer" in heads[name]}
    assert pointers >= {"inner", "outer", "shared", "last_int"}
    if target != "opencl":
        assert "whole_int" not in pointers
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
