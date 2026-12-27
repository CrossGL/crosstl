"""Forms of candle's Metal kernels: references to a lane's elements, lists of matrices, constants of the program."""

import re

import pytest

import crosstl
from tools.coverage import validators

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


@pytest.mark.parametrize("builtin", ["exp", "cos", "sqrt"])
def test_bfloat_math_deduces_float_for_nested_generic_calls(tmp_path, builtin):
    source = f"""#include <metal_stdlib>
using namespace metal;
template<typename T> T adjust(T value) {{ return value * T(2); }}
template<typename T> T transform(T x) {{ return T(adjust(3 + {builtin}(-x))); }}
kernel void apply(device bfloat* b [[buffer(0)]], device half* h [[buffer(1)]]) {{
    b[0] = transform(b[0]);
    h[0] = transform(h[0]);
    b[1] = adjust(b[1]);
}}
"""
    path = tmp_path / "deduce.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend="metal", format_output=False)
    assert f"return bfloat(adjust_float(3 + {builtin}(-x)));" in code
    assert f"return half(adjust_float16(3 + {builtin}(-x)));" in code
    assert "b[1] = adjust_bfloat16(b[1]);" in code
    if validators.available("metal"):
        verdict = validators.validate("metal", code, "compute")
        assert verdict.accepted, verdict.log


def test_user_math_overload_keeps_its_bfloat_result_in_generic_calls(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
template<typename T> T adjust(T value) { return value; }
bfloat cos(bfloat x) { return x; }
kernel void apply(device bfloat* b [[buffer(0)]]) {
    b[0] = adjust(cos(b[0]));
}
"""
    code = _translate(tmp_path, source, "metal")
    assert "adjust_bfloat16(cos" in code
    assert "adjust_float(" not in code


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


_COMPILERS = {
    "wgsl": "naga",
    "slang": "slangc",
    "directx": "dxc",
    "vulkan": "spirv-val",
}
STATICS = """#include <metal_stdlib>
using namespace metal;
template <typename T, int N> struct S {
  static constant constexpr const int a{N * 2};
  static constant constexpr const int b = {N > 2 ? N + 1 : 1};
  static float f(int i) { return float(i * b + a); }
};
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = S<float, 3>::f(int(i)); }
"""
REDUCERS = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct RMS { uint count; T sum; };
template <typename OP, typename T> struct operation { OP op; METAL_FUNC T operator()(T a, T b) { return op(a, b); } };
template <typename OP, typename T> struct operation<OP, RMS<T>> {
  OP op;
  METAL_FUNC RMS<T> operator()(RMS<T> a, RMS<T> b) { return op(a, b); }
  template <typename U> METAL_FUNC RMS<T> operator()(RMS<T> a, U b) { return this->operator()(a, RMS<T>{0, static_cast<T>(b)}); }
};
template <typename I> struct ix { const I last = 0; METAL_FUNC I operator()(I i) const { return i; } };
template <typename T> struct Load { METAL_FUNC RMS<T> operator()(RMS<T> a, RMS<T> b) { a.sum += b.sum * b.sum; a.count += 1; return a; } };
template <typename T, typename R, typename OP, typename X> struct loader { operation<OP, R> operate;
  METAL_FUNC R operator()(R v, X x, device const T* src, uint i) { v = operate(v, src[x(i)]); return v; } };
#define K(NAME, T) kernel void NAME(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { loader<T, RMS<float>, Load<float>, ix<uint>> load; ix<uint> x; RMS<float> v = load(RMS<float>{0, 0}, x, o, i); o[i] = static_cast<T>(v.sum); }
K(kf, float)
K(kh, half)
K(kb, bfloat)
"""
SHUFFLE = """#include <metal_stdlib>
using namespace metal;
METAL_FUNC bfloat simd_shuffle_down(bfloat value, ushort delta) {
    return as_type<bfloat>(simd_shuffle_down(as_type<ushort>(value), delta));
}
struct Exp { template <typename T> METAL_FUNC T operator()(T a) { return fast::exp(a); }
METAL_FUNC bfloat operator()(bfloat a) { return static_cast<bfloat>(fast::exp(a)); } };
struct Div { METAL_FUNC bfloat operator()(bfloat a, bfloat b) { return static_cast<bfloat>(fast::divide(a, b)); } };
kernel void k(device bfloat* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  bfloat x = o[i]; Exp e; Div d;
  o[i] = simd_shuffle_down(x, 1) + e(x) + d(x, x); }
"""
OVERLOADS = """#include <metal_stdlib>
using namespace metal;
struct M { bfloat m; bfloat d; };
long pick(long v, ushort n) { return v + n; }
bfloat pick(bfloat v, ushort n) { return v * bfloat(n); }
M join(M a, M b) { return M{a.m + b.m, a.d + b.d}; }
M join(M a, bfloat b) { return join(a, M{b, bfloat(1)}); }
kernel void k(device bfloat* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  M v = join(M{o[i], o[i + 1]}, o[i + 2]);
  v = join(v, M{pick(v.m, 2), v.d});
  o[i] = v.m / v.d;
}
kernel void wide(device long* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = pick(o[i], 3); }
"""

REFERENCES = """#include <metal_stdlib>
using namespace metal;
METAL_FUNC uint nonzero(uint n) { return n == 0 ? 1 : n; }
template <typename IndexT, bool STRIDED> struct indexer_t;
template <typename IndexT> struct indexer_t<IndexT, true> {
  constant const uint& num_dims; constant const uint* dims; constant const uint* strides; const IndexT last_dim;
  METAL_FUNC IndexT operator()(IndexT i) const { IndexT r = 0; for (uint d = num_dims; d-- > 0;) { r += (i % dims[d]) * strides[d]; i /= dims[d]; } return r; }
};
template <typename T, typename I> METAL_FUNC void red(I x, device const T* src, device uint* o, uint i) { o[i] = uint(src[x(i)]); }
kernel void k(constant uint& num_dims, constant uint* dims, constant uint* strides, device const float* src, device uint* o, uint i [[thread_position_in_grid]], uint block_dim [[threads_per_threadgroup]]) {
  indexer_t<uint, true> indexer { num_dims, dims, strides, dims[num_dims - 1] };
  switch (block_dim) { case 1: { red<float>(indexer, src, o, i); break; } case 2: { red<float>(indexer, src, o, i + 1); break; } }
}
"""
RETURNS = """#include <metal_stdlib>
using namespace metal;
void put(device float* o, uint i, float v) { o[i] = v; }
void both(device float* o, uint i) { if (i > 3) return put(o, i, 1.0f); put(o, i, 2.0f); }
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 1) { return both(o, i); } o[i] += 1; return put(o, i + 9, 0); }
"""
NUMBERS = """#include <metal_stdlib>
using namespace metal;
template <typename T> kernel void k(device const T* m [[buffer(0)]], device float4* o [[buffer(1)]], constant float& slope [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const bool some = i > 2;
  o[i] = fmax(o[i], o[i + 1] * 2 + float4(some ? slope * m[i] : 0.0f));
  o[i + 2] = some ? slope : float4(m[i]);
}
template [[host_name("kh")]] kernel void k<half4>(device const half4*, device float4*, constant float&, uint);
template [[host_name("kf")]] kernel void k<float4>(device const float4*, device float4*, constant float&, uint);
"""
CHOICES = """#include <metal_stdlib>
using namespace metal;
#define MIN(x, y) ((x) < (y) ? (x) : (y))
kernel void k(device int* o [[buffer(0)]], constant int64_t& IH [[buffer(1)]], constant int& k1 [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const int s = o[i]; const int eh = MIN(s + k1, IH); o[i] = eh; float f = o[i] > 0 ? IH : 1.5f; o[i] += int(f);
}
"""


@pytest.mark.parametrize("target", ["wgsl", "slang", "directx", "vulkan"])
@pytest.mark.parametrize(
    "source",
    [
        REFERENCES,
        RETURNS,
        STATICS,
        CHOICES,
        NUMBERS,
        REDUCERS,
        SHUFFLE,
        OVERLOADS,
        OVERLOADS.replace("bfloat", "half"),
    ],
)
def test_reductions_reach_the_compilers(tmp_path, target, source):
    path = tmp_path / "k.metal"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not validators.command(_COMPILERS[target]):
        pytest.skip(f"no compiler for {target}")
    language = {"directx": "hlsl", "vulkan": "spirv"}.get(target, target)
    result = validators.validate(language, code, "compute")
    assert result.accepted, result.log


def test_a_number_in_braces_is_a_static_member(tmp_path):
    code = _translate(tmp_path, STATICS, "wgsl")
    assert "((i * 4) + 6)" in code


def test_a_function_object_called_in_an_index_of_another_call(tmp_path):
    code = _translate(tmp_path, REDUCERS, "cgl")
    assert "src[ix_uint__operator_call(x, i)]" in code
