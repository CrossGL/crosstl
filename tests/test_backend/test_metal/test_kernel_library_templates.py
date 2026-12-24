"""Template shapes of large Metal kernel libraries: sorting networks and tiled matrix products.

Each test holds one shape that was refused, or whose output was not valid Metal.
"""

import re

import pytest

import crosstl
from crosstl.backend.Metal.static_member_calls import MetalDependentMemberCallRefusal

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal", suffix=".metal"):
    path = tmp_path / f"library{suffix}"
    path.write_text(HEADER + source if suffix == ".metal" else source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _body(output, name):
    start = output.index(f" {name}(")
    return output[start : output.index("\n}", start)]


def _struct_names(output):
    return re.findall(r"(?m)^struct (?:alignas\(\d+\) )?(\w+) \{", output)


INTEGER_CONSTRAINTS = """
template <typename T, short N, int OFFSET, ::metal::enable_if_t<(OFFSET < N), bool> = true>
inline void put(thread T (&v)[N]) { v[0] = T(OFFSET); }
template <typename T, short N, int OFFSET, ::metal::enable_if_t<(OFFSET >= N), bool> = true>
inline void put(thread T (&v)[N]) { v[1] = T(OFFSET / N); }
kernel void go(device float* out [[buffer(0)]]) {
  float v[4] = {0, 0, 0, 0};
  put<float, 4, 1>(v);
  put<float, 4, 4>(v);
  put<float, 4, 16>(v);
  out[0] = v[0] + v[1];
}
"""


def test_constraint_that_compares_integer_arguments(tmp_path):
    output = _translate(tmp_path, INTEGER_CONSTRAINTS)
    assert "v[0] = float(1);" in _body(output, "put_float_4_1")
    assert "v[1] = float(4 / 4);" in _body(output, "put_float_4_4")
    assert "v[1] = float(16 / 4);" in _body(output, "put_float_4_16")


LATER_DECLARATORS = """
template <typename T, ::metal::enable_if_t<sizeof(T) == 4, bool> = true>
inline bool less(T a, T b, uint i, uint j) { return a < b || i < j; }
template <typename T, ::metal::enable_if_t<sizeof(T) == 2, bool> = true>
inline bool less(T a, T b, uint i, uint j) { return b < a || i < j; }
kernel void go(const device half* v [[buffer(0)]], const device uint* idx [[buffer(1)]],
               device uint* out [[buffer(2)]], uint g [[thread_position_in_grid]]) {
  half a = v[g], b = v[g + 1];
  uint i = idx[g], j = idx[g + 1];
  out[g] = less(a, b, i, j) ? 1u : 0u;
}
"""


def test_later_names_of_a_declaration_have_its_type(tmp_path):
    output = _translate(tmp_path, LATER_DECLARATORS)
    assert "less_half(a, b, i, j)" in output
    assert "b < a" in _body(output, "less_half")


SHADOWED_BUFFER = """
template <typename T, ::metal::enable_if_t<sizeof(T) == 2, bool> = true>
inline T twice(T v) { return v + v; }
template <typename T, ::metal::enable_if_t<sizeof(T) == 4, bool> = true>
inline T twice(T v) { return v * T(2); }
kernel void one(const device ulong* v [[buffer(0)]], device float* o [[buffer(1)]]) {
  o[0] = float(v[0]);
}
inline float direct(float a) { float v = a; return twice(v); }
kernel void two(device float* o [[buffer(1)]]) { o[0] = direct(o[2]); }
"""


def test_local_variable_hides_the_buffer_of_an_earlier_function(tmp_path):
    output = _translate(tmp_path, SHADOWED_BUFFER)
    assert "return twice_float(v);" in _body(output, "direct")


THREADGROUP_ARRAY = """
struct cplx { float re; float im; };
typedef cplx complex64_t;
struct Sum {
  template <typename T> T scan(T v) { return v; }
  complex64_t scan(complex64_t v) { return complex64_t{v.im, v.re}; }
};
kernel void go(device complex64_t* o [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  Sum op;
  threadgroup complex64_t sums[32];
  sums[i] = o[i];
  o[i] = op.scan(sums[i]);
}
"""


def test_qualified_array_of_an_aliased_struct_does_not_hide_itself(tmp_path):
    # One scanner records the declaration at `threadgroup`, another at `complex64_t`.
    assert "(op, sums[i])" in _translate(tmp_path, THREADGROUP_ARRAY)


SPECIALIZED_TRAIT = """
template <typename T> struct key_bits { using type = uint; };
template <> struct key_bits<half> { using type = ushort; };
template <typename T, ::metal::enable_if_t<!::metal::is_floating_point_v<T>, bool> = true>
inline T first(T seed) { return seed ? T(0) : T(~T(0)); }
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline T first(T seed) { return seed ? T(-1) : T(1); }
template <typename T>
kernel void go(device T* out [[buffer(0)]], constant bool& d [[buffer(1)]]) {
  using K = typename key_bits<T>::type;
  K a = first<K>(K(d));
  T b = first<T>(T(d));
  out[0] = T(a) + b + T(first<typename key_bits<T>::type>(K(d)));
}
template [[host_name("narrow")]] kernel void go<half>(device half*, constant bool&);
template [[host_name("wide")]] kernel void go<float>(device float*, constant bool&);
"""


def test_member_type_of_an_explicit_specialization(tmp_path):
    output = _translate(tmp_path, SPECIALIZED_TRAIT)
    narrow, wide = _body(output, "narrow"), _body(output, "wide")
    # The alias `K` means another type in each kernel, so it can't name one shared helper.
    assert narrow.count("first_ushort(") == 2 and narrow.count("first_half(") == 1
    assert wide.count("first_uint(") == 2 and wide.count("first_float(") == 1
    assert "first_K" not in output


TILES = """
template <typename T, int C> struct Frag {
  static constexpr constant int kElems = C;
  typedef metal::vec<T, C> v;
  static void mma(thread v& d, thread v& a, thread v& b) { d = a * b + d; }
};
template <typename T, int M, class F = Frag<T, 4>>
struct Tile {
  using frag_t = F;
  static constexpr constant int kElems = F::kElems;
  typename frag_t::v val[M];
  thread typename frag_t::v& at(int i) thread { return val[i]; }
};
template <typename T, int M>
METAL_FUNC void matmad(thread Tile<T, M>& D, thread Tile<T, M>& A, thread Tile<T, M>& B) {
  for (int m = 0; m < M; ++m) { %s::mma(D.at(m), A.at(m), B.at(m)); }
}
template <typename T, int M>
struct Product {
  using frag = Frag<T, 4>;
  Tile<T, M%s> C;
  Tile<T, M%s> A;
  Tile<T, M> B;
  void mma(device float4* out) thread {
    A.val[0] = out[0];
    B.val[0] = out[1];
    matmad(C, A, B);
  }
};
kernel void go(device float4* out [[buffer(0)]]) {
  thread Product<float, 2> m;
  m.C.val[0] = 1;
  m.mma(out);
  out[0] = m.C.val[0];
}
"""


@pytest.mark.parametrize("written", ("", ", frag", ", Frag<T, 4>"))
@pytest.mark.parametrize("owner", ("Tile<T, M>::frag_t", "Frag<T, 4>"))
def test_generic_helper_that_calls_a_dependent_member(tmp_path, owner, written):
    output = _translate(tmp_path, TILES % (owner, written, written))
    # Writing out a default argument names the same struct, and each struct is declared once.
    names = _struct_names(output)
    assert len(names) == len(set(names))
    assert [name for name in names if name.startswith("Tile")] == ["Tile_float_2"]
    assert re.search(r"Frag_float_4__mma\(D\.val\[m\]", _body(output, "matmad_float_2"))


def test_dependent_member_call_without_an_entry_point_is_still_refused(tmp_path):
    source = (TILES % ("Tile<T, M>::frag_t", "", "")).split(
        "template <typename T, int M>\nstruct Product"
    )[0]
    with pytest.raises(MetalDependentMemberCallRefusal):
        _translate(tmp_path, source)


NESTED_STRUCT = """
template <typename T, short A, short V>
struct Loader {
  threadgroup T* dst;
  const device T* src;
  struct alignas(A * sizeof(T)) Chunk { uint8_t v[sizeof(T) * V]; };
  void load() const thread {
    *((threadgroup Chunk*)(&dst[0])) = *((const device Chunk*)(&src[0]));
  }
};
kernel void go(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
               uint i [[thread_index_in_threadgroup]]) {
  threadgroup float t[8];
  thread Loader<float, 1, 8> l{t, in};
  if (i == 0) l.load();
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[i] = t[i];
}
"""


def test_nested_struct_that_depends_on_the_parameters_of_its_template(tmp_path):
    output = _translate(tmp_path, NESTED_STRUCT)
    chunks = re.findall(
        r"struct alignas\((\d+)\) \w*Chunk \{\s*uchar v\[(\d+)\];", output
    )
    assert chunks == [("4", "32")]


CONSTRUCTED_ARRAY = """
struct Pair {
  float a; float b;
  constexpr Pair(float x, float y) thread : a(x), b(y) {}
  constexpr Pair() thread : a(0), b(0) {}
  constexpr Pair() threadgroup : a(0), b(0) {}
};
kernel void go(device float* out [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup Pair p[(false ? 16 * 66 : 64 * 18)];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  out[i] = p[i].a;
}
"""


def test_boolean_literal_in_the_extent_of_an_array_of_constructed_structs(tmp_path):
    output = _translate(tmp_path, CONSTRUCTED_ARRAY)
    assert "threadgroup Pair p[false ? 16 * 66 : 64 * 18];" in output


CROSSGL_EXTENT = """shader main { compute {
  layout(local_size_x = 8) in;
  void main(uint i @ gl_LocalInvocationIndex) { float[true ? 4 : 2] b; b[0] = 1.0; }
} }"""


def test_metal_output_spells_a_boolean_literal_in_an_array_extent(tmp_path):
    output = _translate(tmp_path, CROSSGL_EXTENT, suffix=".cgl")
    assert "float b[true ? 4 : 2];" in output


INSTANTIATIONS = """
template <typename T, short N, bool S>
kernel void sort(const device T* i [[buffer(0)]], device T* o [[buffer(1)]]) { o[0] = S ? i[0] : i[N]; }
#define ONE(T, P, S, X) template%s[[host_name("sort_" #T "_t" #P X)]] kernel void sort<T, P, S>(const device T*, device T*);
#define BOTH(T, P) ONE(T, P, false, "") ONE(T, P, true, "_stable")
BOTH(float, 32); BOTH(half, 64);
"""


@pytest.mark.parametrize("space", ("", " "))
def test_instantiations_name_their_kernels_with_and_without_a_space(tmp_path, space):
    output = _translate(tmp_path, INSTANTIATIONS % space)
    assert re.findall(r"kernel void (\w+)\(", output) == [
        "sort_float_t32",
        "sort_float_t32_stable",
        "sort_half_t64",
        "sort_half_t64_stable",
    ]
