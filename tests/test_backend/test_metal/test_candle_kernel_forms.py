"""Forms of candle's Metal kernels: references to a lane's elements, lists of matrices, constants of the program."""

import re

import pytest

import crosstl

MATRICES = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
template<typename T, int TM, int TN> struct K {
  static void run(device T* o, const device T* a, uint lane) {
    simdgroup_matrix<T, 8, 8> A[2];
    simdgroup_load(A[0], a, 8);
    simdgroup_load(A[1], a + 64, 8);
    simdgroup_matrix<T, 8, 8> results[TM * TN] = {simdgroup_matrix<T, 8, 8>(0)};
    for (short i = 0; i < TM; i++) {
      for (short j = 0; j < TN; j++) {
        simdgroup_multiply_accumulate(results[i * TN + j], A[i], A[j], results[i * TN + j]);
        thread const auto& accum = results[i * TN + j].thread_elements();
        o[lane + 64 * (i * TN + j)] = accum[0];
        o[lane + 64 * (i * TN + j) + 32] = accum[1];
        CHANGE
      }
    }
  }
};
kernel void k(device float* o [[buffer(0)]], const device float* a [[buffer(1)]],
              uint lane [[thread_index_in_simdgroup]]) { K<float, 2, 2>::run(o, a, lane); }
"""
CLASS = """#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;
template<typename T, int TM, int TN> struct K {
  simdgroup_matrix<T, 8, 8> A[TM];
  simdgroup_matrix<T, 8, 8> results[TM * TN] = { simdgroup_matrix<T, 8, 8>(0) };
  const short tm;
  short sm;
  METAL_FUNC K(ushort g [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) : tm(8 * (g / 2)) { sm = lane % 4; }
  METAL_FUNC void mma(const threadgroup T* a) {
    a += tm;
    for (short i = 0; i < TM; i++) simdgroup_load(A[i], a + 64 * i, 8);
    for (short i = 0; i < TM; i++) for (short j = 0; j < TN; j++) simdgroup_multiply_accumulate(results[i * TN + j], A[i], A[j], results[i * TN + j]);
  }
  template<typename U> METAL_FUNC void epi(thread const U& u) {
    for (short i = 0; i < TM; i++) for (short j = 0; j < TN; j++) {
      thread auto& accum = results[i * TN + j].thread_elements();
      accum[0] = u.apply(accum[0]); accum[1] = u.apply(accum[1]);
    }
  }
  METAL_FUNC void out(device T* o) const {
    for (short i = 0; i < TM; i++) for (short j = 0; j < TN; j++) {
      thread const auto& accum = results[i * TN + j].thread_elements();
      o[sm + 64 * (i * TN + j)] = accum[0]; o[sm + 4] = accum[1];
    }
  }
};
struct Twice { static float apply(float x) { return 2 * x; } };
kernel void k(device float* o [[buffer(0)]], const threadgroup float* a [[threadgroup(0)]], uint g [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
 thread K<float, 2, 2> m(g, lane); m.mma(a); Twice t; m.epi(t); m.out(o); }
"""
CONSTANTS = """#include <metal_stdlib>
using namespace metal;
constant uint LIMIT = 32767;
template<uint Y> constexpr uint div_ceil(uint x) { return x / Y + (x % Y > 0); }
template<uint X, uint Y> constexpr uint div_ceil() { return X / Y + (X % Y > 0); }
template<typename T> METAL_FUNC uint most(uint n) { return min(n, div_ceil<LIMIT, sizeof(T)>()); }
kernel void k(device uint* o [[buffer(0)]], uint l [[thread_position_in_grid]]) {
  o[l] = most<float>(l) + div_ceil<3>(l);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "k.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return re.sub(r"\s+", " ", code)


@pytest.mark.parametrize(
    "target", ["metal", "wgsl", "slang", "directx", "opengl", "vulkan"]
)
def test_a_list_of_matrices_and_references_to_their_elements(tmp_path, target):
    code = _translate(tmp_path, MATRICES.replace("CHANGE", ""), target)
    if target == "metal":
        # The elements that the list leaves out are zero.
        assert "results_index = 1; results_index < int(2 * 2)" in code
        assert "results[i * 2 + j].thread_elements()[1]" in code


def test_a_reference_whose_index_changes_is_not_replaced(tmp_path):
    source = MATRICES.replace("CHANGE", "j += 1; o[0] = accum[0];")
    with pytest.raises(Exception, match="auto&"):
        _translate(tmp_path, source, "wgsl")


@pytest.mark.parametrize(
    "target", ["metal", "wgsl", "slang", "directx", "opengl", "vulkan"]
)
def test_matrices_that_a_class_holds(tmp_path, target):
    code = _translate(tmp_path, CLASS, target)
    if target == "metal":
        assert "results[0] = simdgroup_matrix<float, 8, 8>(float(0))" in code
    if target == "slang":
        # A helper gets the value from its call; Slang has no semantic for it.
        assert "gl_SubgroupID" not in code


def test_a_constant_of_the_program_is_a_template_argument(tmp_path):
    code = _translate(tmp_path, CONSTANTS, "wgsl")
    assert "min(n, div_ceil_32767_4())" in code
