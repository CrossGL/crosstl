"""Helper templates of kernel libraries: argument types, trait aliases, aligned structs and late instantiations."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.backend.Metal.reference_locals import replace_reference_locals

HEADER = """#include <metal_stdlib>
using namespace metal;
"""
WIDER = """
namespace lib {
template <typename T> using complex = metal::vec<T, 2>;
namespace detail {
template <typename T> struct Wider { using type = T; };
template <> struct Wider<half> { using type = float; };
template <> struct Wider<complex<half>> { using type = complex<float>; };
}
template <typename T> using wider_t = typename detail::Wider<T>::type;
}
"""


def translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize(
    "element, wide", [("half", "float"), ("half2", "float2"), ("float", "float")]
)
def test_a_cast_through_a_trait_alias_types_the_argument(tmp_path, element, wide):
    output = translate(
        tmp_path,
        WIDER + f"""
struct Mul {{ template <typename T> T operator()(const T a, const T b) {{ return a * b; }} }};
template <typename T, typename F>
kernel void k(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
  T a = o[i];
  F f;
  o[i] = T(f(::lib::wider_t<T>(a), ::lib::wider_t<T>(a)));
}}
template [[host_name("a")]] kernel void k<{element}, Mul>(device {element}* o [[buffer(0)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert re.search(rf"{wide} \w+\(.*, {wide} a, {wide} b\)", output)


def test_a_pointer_to_a_trait_alias_does_not_stop_deduction(tmp_path):
    output = translate(
        tmp_path,
        WIDER + """
namespace lib {
template <typename T>
wider_t<T> total(threadgroup wider_t<T>* data, T value, unsigned index) {
  auto sum = simd_sum(static_cast<wider_t<T>>(value));
  data[index] = sum;
  return data[0];
}
}
template <typename T>
kernel void k(device T* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup lib::wider_t<T> scratch[8];
  T value = 0;
  value += o[i];
  o[i] = static_cast<T>(lib::total(scratch, value, i));
}
template [[host_name("a")]] kernel void k<half>(device half* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]);
""",
    )
    assert re.search(r"float total_half\(threadgroup float\* data, half value", output)


def test_array_parameters_and_library_array_elements(tmp_path):
    output = translate(
        tmp_path,
        WIDER + """
constant uint D = 4;
template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true> T scale(T a, T b) { return a * b; }
template <typename T, typename A>
inline A inner(device const T* v, threadgroup A rows[D][D], uint2 t) {
  A sum = 0;
  rows[t.y][t.x] = v[t.x];
  sum += rows[0][t.x];
  return sum;
}
template <typename T>
kernel void k(device T* o [[buffer(0)]], device const T* v [[buffer(1)]],
              constant array<lib::wider_t<T>, 2>& factors [[buffer(2)]],
              uint2 t [[thread_position_in_threadgroup]]) {
  threadgroup lib::wider_t<T> rows[D][D];
  auto sum = inner(v, rows, t);
  o[t.x] = static_cast<T>(scale(factors[0], sum));
}
template [[host_name("a")]] kernel void k<half>(device half* o [[buffer(0)]], device const half* v [[buffer(1)]],
    constant array<lib::wider_t<half>, 2>& factors [[buffer(2)]], uint2 t [[thread_position_in_threadgroup]]);
""",
    )
    assert "float scale_float(float a, float b)" in output
    assert "scale_float(factors[0], sum)" in output


REFERENCE = """
namespace lib {
template <typename T, typename U> using common = decltype(U(0) + T(0));
template <typename T, typename U> inline common<T, U> mul(const T x, const U y) { return x * y; }
}
struct Params { ::metal::array<uint, 4> strides; uint count; };
template <typename T>
static T total(device T* values, uint32_t stride, uint32_t count) {
  T sum = 0;
  for (uint32_t j = 0; j < count; j++) { sum += lib::mul(values[j * stride], values[j]); }
  return sum;
}
template <typename T>
kernel void k(device T* o [[buffer(0)]], constant Params& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  %s
  auto count = p.count;
  auto stride = strides[count + 1];
  o[i] = total(o, stride, count);
}
template [[host_name("a")]] kernel void k<half>(device half* o [[buffer(0)]], constant Params& p [[buffer(1)]], uint i [[thread_position_in_grid]]);
"""


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
@pytest.mark.parametrize(
    "declaration",
    [
        "constant auto& strides = p.strides;",
        "constant metal::array<uint, 4>& strides = p.strides;",
        "constant auto& all = p; constant auto& strides = all.strides;",
    ],
)
def test_references_to_members_type_the_arguments(tmp_path, declaration, backend):
    output = translate(tmp_path, REFERENCE % declaration, backend)
    assert re.search(r"uint stride = \w[\w.\[\]]*strides\[", output), output
    assert re.search(r"= .*total_half\w*\(", output), output
    assert "strides =" not in output


@pytest.mark.parametrize(
    "body",
    [
        # The path names another object where the reference is used.
        "thread auto& first = pair.left; { Pair pair = {7, 8}; pair.left = 9; o[i] = first + pair.left; }",
        "thread auto& first = pair.left; { int first = 3; o[i] = first; }",
        # A swizzle is a copy, so later writes to the vector do not reach it.
        "const thread auto& low = both.xy; both.x = 5; o[i] = low.x;",
    ],
)
def test_references_that_cannot_be_replaced_stay(body):
    source = f"void f(device int* o, uint i) {{ Pair pair = {{1, 2}}; int4 both = 0; {body} }}"
    assert replace_reference_locals(MetalPreprocessor(), source) == source


def test_replaced_references_reach_the_object(tmp_path):
    output = translate(
        tmp_path,
        """
struct Pair { int left; int right; };
kernel void k(device int* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Pair pair = {1, 2};
  int a = 2;
  thread auto& first = pair.left;
  first += a * first;
  o[i] = pair.left;
}
""",
        "directx",
    )
    assert "pair.left += (a * pair.left)" in output.replace(
        "a * pair.left;", "(a * pair.left)"
    )


@pytest.mark.parametrize("backend", ["directx", "opengl"])
def test_a_reference_to_the_elements_of_a_matrix_reaches_the_matrix(tmp_path, backend):
    output = translate(
        tmp_path,
        """
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  simdgroup_float8x8 m = simdgroup_float8x8(2.0f);
  thread auto& e = m.thread_elements();
  e[1] *= 3.0f;
  o[i] = m.thread_elements()[1];
}
""",
        backend,
    )
    assert re.search(r"m\[1\] \*= 3\.0", output), output


def test_braced_arguments_and_static_members_of_late_instantiations(tmp_path):
    output = translate(
        tmp_path,
        """
template <typename T> struct Atomics {};
template <> struct Atomics<float> {
  using type = atomic<float>;
  static inline void add(device type* data, long offset, float value) {
    atomic_fetch_add_explicit(data + offset, value, memory_order_relaxed);
  }
};
template <typename T> using atomics_t = typename Atomics<T>::type;
template <typename T, typename I>
static void add_at(device atomics_t<T>* data, int2 at, vec<I, 2> stride, float value) {
  Atomics<T>::add(data, at.y * stride.y + at.x * stride.x, static_cast<T>(value));
}
template <typename T, typename I>
kernel void k(device atomics_t<T>* o [[buffer(0)]], constant vec<I, 2>& stride [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
  int a = i;
  vec<I, 2> s = {stride.x, stride.y};
  add_at<T>(o, {a, a + 1}, s, 2.0f);
}
template [[host_name("a")]] kernel void k<float, long>(device atomics_t<float>* o [[buffer(0)]],
    constant vec<long, 2>& stride [[buffer(1)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert "add_at_float_long(o, {a, a + 1}, s, 2.0)" in output
    assert re.search(r"Atomics_float__add\(data, ", output)


def test_a_functor_called_on_the_result_of_a_functor(tmp_path):
    # The inner call used to keep its source spelling, which names no function of the output.
    output = translate(
        tmp_path,
        """
struct Twice { template <typename T> T operator()(T a) { return a + a; } };
template <typename T> struct Finish { T operator()(T value, uint) { return value - T(1); } };
template <typename T, typename F>
kernel void k(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  F f;
  o[i] = Finish<T>()(f(o[i]), i);
}
template [[host_name("a")]] kernel void k<float, Twice>(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert re.search(
        r"o\[i\] = Finish_float__operator_call\w*\(Twice__operator_call__float\(f, o\[i\]\), i\)",
        output,
    )


ALIGNED = """
namespace lib {
template <typename T, int N> struct alignas(sizeof(T) * N) aligned { T v[N]; };
}
template <typename T, int N, bool PACKED, typename I>
inline lib::aligned<T, N> load(device const T* m, I at, I stride) {
  using Vec = lib::aligned<T, N>;
  if (PACKED) { return *((const device Vec*)(&m[at])); }
  Vec r;
  for (int i = 0; i < N; ++i) { r.v[i] = m[(at + i) * stride]; }
  return r;
}
kernel void k(device float* o [[buffer(0)]], device const float* m [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  using Vec = lib::aligned<float, 4>;
  const int at = int(i) * 4, stride = 2;
  Vec a = load<float, 4, false>(m, at, stride);
  Vec b = load<float, 4, true>(m, at, stride);
  o[i] = a.v[0] + b.v[3];
}
"""


def test_templates_of_aligned_structs(tmp_path):
    output = translate(tmp_path, ALIGNED)
    assert re.search(r"struct alignas\(16\) aligned_float_4 \{\s*float v\[4\];", output)
    assert "aligned_float_4 load_float_4_false_int(" in output
    assert "aligned_float_4 a = load_float_4_false_int(m, at, stride);" in output


def test_pointer_arguments_choose_among_explicit_calls(tmp_path):
    output = translate(
        tmp_path,
        """
template <bool UP> inline void tile(device float* a, uint n, bool d) { a[n] = UP == d ? 1.0f : 2.0f; }
template <bool UP> inline void tile(device float2*, uint, bool) {}
template <bool UP, typename T>
kernel void k(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { tile<UP>(o, i * 2, i == 3); }
template [[host_name("a")]] kernel void k<true, float>(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]);
template [[host_name("b")]] kernel void k<false, float2>(device float2* o [[buffer(0)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert re.search(r"void tile_true_float\w*\(device float\* a", output)
    assert re.search(r"void tile_false_float2\w*\(.*device float2\*", output)


TILES = """
namespace lib {
template <typename T, typename U> using common = decltype(U(0) + T(0));
template <typename T, typename U> inline common<T, U> mul(const T x, const U y) { return x * y; }
}
constant uint D = 16;
template <typename T, typename A>
inline A inner(device const T* a, constant metal::array<uint2, 3>& strides, threadgroup A left[D][D], uint2 tid) {
  A sum = 0;
  left[tid.y][tid.x] = static_cast<A>(a[tid.x * strides[0].x]);
  for (uint k = 0; k < D; k++) { sum += lib::mul(left[tid.y][k], left[k][tid.x]); }
  return sum;
}
template <typename T>
kernel void k(device const T* a [[buffer(0)]], device T* o [[buffer(1)]], constant metal::array<uint2, 3>& strides [[buffer(2)]],
              uint2 tid [[thread_position_in_threadgroup]]) {
  threadgroup float left[D][D];
  o[tid.x] = static_cast<T>(inner(a, strides, left, tid));
}
template [[host_name("a")]] kernel void k<half>(device const half* a [[buffer(0)]], device half* o [[buffer(1)]],
    constant metal::array<uint2, 3>& strides [[buffer(2)]], uint2 tid [[thread_position_in_threadgroup]]);
"""


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_an_argument_for_a_concrete_parameter_needs_no_type(tmp_path, backend):
    # `D` is a constant of the file, not a template parameter left without an argument.
    output = translate(tmp_path, TILES, backend)
    assert re.search(r"= .*inner_half_float\w*\(", output), output
    assert re.search(r"sum \+?= .*mul_float_float\(", output), output
