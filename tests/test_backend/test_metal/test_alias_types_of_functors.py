"""Alias templates and local aliases that name the types a materialized Metal function computes in."""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import (
    MetalPreprocessor,
    MetalTemplateSpecializationError,
)

PRELUDE = "#include <metal_stdlib>\nusing namespace metal;\n"


def translate(tmp_path, source):
    path = tmp_path / "program.metal"
    path.write_text(PRELUDE + source, encoding="utf-8")
    return crosstl.translate(str(path), backend="metal", format_output=False)


PRODUCTS = """
template <typename T> struct opmath { using type = T; };
template <> struct opmath<half> { using type = float; };
template <typename T> using opmath_t = typename opmath<T>::type;
namespace c10 { namespace metal {
template <typename T, typename U> inline opmath_t<T> mul(const T x, const U y) { return x * y; }
template <typename T> inline ::metal::enable_if_t<!::metal::is_same_v<T, long>, T> prod(T v) { return ::metal::simd_product(v); }
template <typename T> inline ::metal::enable_if_t<::metal::is_same_v<T, long>, T> prod(T v) { v *= 3; return v; }
template <typename T> opmath_t<T> tprod(threadgroup opmath_t<T>* d, T v, unsigned i, unsigned n) { auto rc = prod(static_cast<opmath_t<T>>(v)); d[i] = rc; return d[0]; }
}}
using namespace c10::metal;
template <typename TO> struct ProdOp {
  using acc_t = opmath_t<TO>;
  static inline acc_t combine(acc_t a, acc_t b) { return c10::metal::mul(a, b); }
  static inline acc_t simd_reduce(acc_t v) { return c10::metal::prod(v); }
  static inline acc_t threadgroup_reduce(threadgroup acc_t* s, acc_t v, uint i, uint n) { return c10::metal::tprod(s, v, i, n); }
};
template <typename T, template <typename> class OpFn>
kernel void red(device T* o [[buffer(0)]], threadgroup opmath_t<T>* s [[threadgroup(0)]], uint i [[thread_index_in_threadgroup]], uint n [[threads_per_threadgroup]]) {
  using Op = OpFn<T>;
  opmath_t<T> a = o[i];
  a = Op::combine(a, a); a = Op::simd_reduce(a); a = Op::threadgroup_reduce(s, a, i, n);
  o[i] = a;
}
template [[host_name("rf")]] kernel void red<float, ProdOp>(device float*, threadgroup float*, uint, uint);
template [[host_name("rh")]] kernel void red<half, ProdOp>(device half*, threadgroup float*, uint, uint);
template [[host_name("rl")]] kernel void red<long, ProdOp>(device long*, threadgroup long*, uint, uint);
template [[host_name("ri")]] kernel void red<int, ProdOp>(device int*, threadgroup int*, uint, uint);
"""


def test_the_members_of_a_functor_call_the_instance_of_their_own_type(tmp_path):
    code = translate(tmp_path, PRODUCTS)
    for name, spelled in (("float", "float"), ("long", "int64_t"), ("int", "int")):
        header = f"{spelled} ProdOp_{name}__combine({spelled} a, {spelled} b)"
        body = code[code.index(header) :]
        assert f"mul_{name}_{name}(a, b)" in body[: body.index("}")]
        body = code[code.index(f"{spelled} ProdOp_{name}__threadgroup_reduce(") :]
        assert f"tprod_{name}(s, v, i, n)" in body[: body.index("}")]


TILE = """
#define STEEL_CONST static constant constexpr const
template <typename T, int R, int C> struct Frag {
  STEEL_CONST int kCols = C;
  typedef metal::vec<T, C> frag_type;
};
template <typename T, int N, typename MMAFrag_ = Frag<T, 1, 2>> struct Tile {
  using MMAFrag_t = MMAFrag_;
  STEEL_CONST int kRows = N;
  typedef typename MMAFrag_t::frag_type frag_type;
  typedef T elem_type;
  frag_type v[N];
  METAL_FUNC thread frag_type& at(short i) { return v[i]; }
};
template <typename T>
[[kernel]] void k(device T* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  using frag_t = Frag<T, 1, 2>;
  Tile<T, 3, frag_t> Stile;
  Stile.at(0) = 0; Stile.at(1) = 1; Stile.at(2) = 2;
  if (a[0] > 1) {
    using stile_t = decltype(Stile);
    using selem_t = typename stile_t::elem_type;
    constexpr auto neg = -metal::numeric_limits<selem_t>::infinity();
    for (short r = 0; r < stile_t::kRows; r++)
      for (short c = 0; c < stile_t::MMAFrag_t::kCols; c++) Stile.at(r)[c] = neg;
  }
  a[i] = Stile.at(1).y;
}
template [[host_name("k")]] [[kernel]] void k<float>(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]);
"""


def test_a_constant_of_a_member_type_of_a_local_alias(tmp_path):
    code = translate(tmp_path, TILE)
    assert "r < 3;" in code
    assert "c < 2;" in code


def test_a_parameter_of_an_unknown_type_does_not_take_the_type_of_another_function():
    source = """using namespace metal;
template <typename T, metal::enable_if_t<metal::is_integral_v<T>, bool> = true> inline T prod(T v) { return v * 3; }
template <typename T, metal::enable_if_t<!metal::is_integral_v<T>, bool> = true> inline T prod(T v) { return v * 5; }
inline float first(float a) { return a; }
inline long second(typename undeclared<long>::type a) { return prod(a); }
kernel void k(device float* o [[buffer(0)]], device long* p [[buffer(1)]]) { o[0] = first(o[0]); p[0] = second(p[0]); }
"""
    with pytest.raises(MetalTemplateSpecializationError, match="types could not be"):
        MetalPreprocessor()._materialize_inferred_constrained_template_function_calls(
            source
        )
