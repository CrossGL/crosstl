"""Kernel libraries: functors passed to helpers, returned references, type constants and pointer overloads."""

import re

import pytest

import crosstl

HEADER = """#include <metal_stdlib>
using namespace metal;
"""
FLOAT8 = """
struct f8 {
  uchar x;
  f8() = default;
  template <typename T> f8(T v) : x(uchar(float(v))) {}
  operator float() const { return float(x); }
};
"""


def translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


FUNCTOR = """
template <typename T> struct Twice {
  static T get(T a) { return a + T(5); }
  T operator()(T a) { return get(a) * 2; }
};
template <typename Op, typename T> inline T apply(Op op, T x) { T first = op.get(x); return op(first); }
"""


@pytest.mark.parametrize("argument", ["op", "Twice<float>{}"])
def test_a_helper_calls_members_of_the_functor_it_is_passed(tmp_path, argument):
    output = translate(
        tmp_path,
        FUNCTOR + f"""
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
  Twice<float> op;
  a[i] = apply({argument}, a[i]) + op.get(3);
}}
""",
    )
    assert "float first = Twice_float__get(x);" in output
    assert "return Twice_float__operator_call(op, first);" in output


SCAN = """
template <typename T> struct Largest {
  static constexpr constant T init = static_cast<T>(numeric_limits<T>::lowest());
  T operator()(T a, T b) { return max(a, b); }
};
template <typename Op, typename T> inline T scan(Op op, T x) { return op(x, Op::init); }
template <typename T, typename Op, int N, typename W = T>
inline void row(const device T* in, device T* out, W start, uint i) {
  Op op;
  W v[N];
  for (int k = 0; k < N; k++) v[k] = in[i + k];
  out[i] = T(op(scan(op, v[N - 1]), start));
}
kernel void k(const device float* in [[buffer(0)]], device float* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  row<float, Largest<float>, 4>(in, out, Largest<float>::init, i);
}
"""


def test_a_functor_constant_reaches_a_helper_instantiated_late(tmp_path):
    output = translate(tmp_path, SCAN)
    assert "Largest_float::init" not in output
    assert "return Largest_float__operator_call(op, x, float(" in output


def test_a_functor_constant_keeps_its_type_as_an_argument(tmp_path):
    output = translate(
        tmp_path,
        """
struct Sum { static constexpr constant long init = 0; long operator()(long a, long b) { return a + b; } };
inline int kind(int) { return 1; }
inline int kind(long) { return 2; }
kernel void k(device int* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Sum op;
  a[i] = kind(Sum::init) + int(op(1, 2));
}
""",
    )
    assert "return 2;" in output
    name = output.split("return 2;")[0].rsplit("inline int ", 1)[1].split("(")[0]
    assert f"{name}(int64_t(0))" in output


def test_an_overload_set_that_calls_itself_is_dropped_with_its_last_caller(tmp_path):
    output = translate(
        tmp_path,
        """
inline long simd_shuffle(long v, ushort lane) { return as_type<long>(metal::simd_shuffle(as_type<uint2>(v), lane)); }
template <typename T> struct Pair { T value; long index; };
template <typename T> inline Pair<T> simd_shuffle(Pair<T> p, ushort lane) {
  Pair<T> r;
  r.value = simd_shuffle(p.value, lane);
  r.index = simd_shuffle(p.index, lane);
  return r;
}
template <typename T> inline Pair<T> last(Pair<T> p) { return simd_shuffle(p, 3); }
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Pair<float> p;
  p.value = a[i];
  p.index = i;
  a[i] = last(p).value;
}
""",
    )
    # The scalar member calls the library, the 64-bit member the overload.
    assert "r.value = simd_shuffle(p.value" in output
    assert "r.index = simd_shuffle_fn(p.index" in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_a_reference_accessor_chosen_by_a_template_flag_is_written(tmp_path, backend):
    output = translate(
        tmp_path,
        """
template <bool by_row> inline device float& at(device float* a, uint row, uint col) {
  if (by_row) { return a[row * 8 + col]; }
  return a[col * 8 + row];
}
template <bool by_row> inline device float& pick(device float* a, uint row, uint col) {
  return by_row ? a[row * 8 + col] : a[col * 8 + row];
}
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  at<true>(a, i, 2) = 3.0f;
  at<false>(a, i, 3) *= 3.0f;
  pick<false>(a, i, 5) = 1.0f;
}
""",
        backend,
    )
    text = output.replace("uint(i)", "i").replace("(int)", "")
    assert "at_" not in text and "pick_" not in text
    assert "* 8" in text


def test_the_address_of_a_returned_reference_is_reinterpreted(tmp_path):
    output = translate(
        tmp_path,
        """
template <bool by_row> inline device float& at(device float* a, uint row, uint col) {
  return by_row ? a[row * 8 + col] : a[col * 8 + row];
}
template <bool by_row> kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  float4 v = *(device const float4*)(&at<by_row>(a, i, 1));
  *(device float4*)(&at<by_row>(a, i + 1, 1)) = v;
}
template [[host_name("r")]] kernel void k<true>(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert "*reinterpret_cast<const device float4*>(&a[uint(i) * 8 + 1])" in output


def test_a_boolean_variable_template_of_the_source_folds_in_a_kernel(tmp_path):
    output = translate(
        tmp_path,
        """
namespace lib {
template <typename T> constexpr constant bool is_complex_v = ::metal::is_same_v<T, float2> || ::metal::is_same_v<T, half2>;
}
template <typename T> kernel void k(device T* a [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  const bool fast = !lib::is_complex_v<T> && n % 4 == 0;
  if constexpr (lib::is_complex_v<T>) { a[i] = a[i + 1]; return; }
  a[i] = fast ? a[i] : a[i + 2];
}
template [[host_name("f")]] kernel void k<float>(device float* a [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]);
template [[host_name("c")]] kernel void k<float2>(device float2* a [[buffer(0)]], constant uint& n [[buffer(1)]], uint i [[thread_position_in_grid]]);
""",
    )
    first, second = output.split("kernel void c(")
    assert "!false && n % 4 == 0" in first and "a[i + 1]" not in first
    assert "!true && n % 4 == 0" in second and "a[i + 1]" in second


@pytest.mark.parametrize(
    "element, member, value",
    [
        ("float", "digits", "24"),
        ("float", "min_exponent", "-125"),
        ("half", "max_exponent", "16"),
        ("half", "digits10", "3"),
        ("bfloat", "digits", "8"),
        ("int", "digits", "31"),
        ("uint", "digits10", "9"),
        ("long", "digits10", "18"),
        ("ulong", "digits10", "19"),
        ("uchar", "is_signed", "false"),
        ("char", "is_signed", "true"),
        ("float", "is_integer", "false"),
        ("int", "radix", "2"),
    ],
)
def test_numeric_limits_constants(tmp_path, element, member, value):
    output = translate(
        tmp_path,
        f"""
template <typename T> inline int limit(T v) {{ return int(numeric_limits<T>::{member}); }}
kernel void k(device int* a [[buffer(0)]], device {element}* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {{
  a[i] = limit(b[i]);
}}
""",
    )
    body = output.split("return ", 1)[1].split(";")[0]
    assert body.replace("(", "").replace(")", "").removeprefix("int") == value


def test_helpers_overloaded_on_the_address_space_of_a_pointer(tmp_path):
    output = translate(
        tmp_path,
        """
template <typename T> inline T at(constant void* p, long o) { return *(constant T*)((constant char*)p + o); }
template <typename T> inline T at(device const void* p, long o) { return *(device const T*)((device const char*)p + o); }
inline float half_of(float v) { return v / 2; }
inline half half_of(half v) { return v / 2; }
kernel void k(device float* a [[buffer(0)]], constant char* c [[buffer(1)]], device const char* d [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  const auto x = half_of(at<float>(d + i, 4));
  a[i] = x + at<float>(c, i);
}
""",
    )
    assert "const float x = " in output
    read = {
        space: output.split(f"({space} void* p")[0].rsplit("inline float ", 1)[1]
        for space in ("constant", "const device")
    }
    assert read["constant"] != read["const device"]
    assert f"{read['constant']}(c, i)" in output
    assert f"{read['const device']}(d + i, 4)" in output


def test_a_pointer_binds_as_it_is_before_it_converts_to_void(tmp_path):
    output = translate(
        tmp_path,
        """
template <typename T> inline T first(device const T* p) { return p[0]; }
template <typename T> inline T first(device const void* p) { return T(3); }
template <typename T> inline T first(constant void* p) { return T(4); }
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = first<float>(a); }
""",
    )
    assert "return p[0];" in output and "float(3)" not in output


def test_a_struct_of_pointers_to_a_constructed_type_is_an_aggregate(tmp_path):
    output = translate(
        tmp_path,
        FLOAT8 + """
struct Args { device const f8* a; device float* o; threadgroup half* t; };
inline void load(thread const Args& args, uint i) { f8 v = args.a[i]; args.t[i] = half(float(v)); }
kernel void k(device const f8* a [[buffer(0)]], device float* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  threadgroup half t[16 * 2];
  const Args args{a, o, t};
  load(args, i);
  args.o[i] = args.t[i];
}
""",
    )
    assert "const Args args = Args{a, o, t};" in output
    # A const structure does not make the memory behind its pointers const.
    assert "args.o[i] = args.t[i];" in output


def test_a_pointer_member_beside_a_default_initializer_keeps_its_address_space(
    tmp_path,
):
    output = translate(
        tmp_path,
        """
struct Scaled { device float* a; float s = 3.0f; };
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Scaled s{a};
  s.a[i] = s.s;
}
""",
    )
    assert "Scaled s = Scaled{a, 3.0};" in output


def test_converted_aggregates_are_compared_as_scalars(tmp_path):
    output = translate(
        tmp_path,
        FLOAT8 + """
kernel void k(device bool* o [[buffer(0)]], device const f8* a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[i] = a[i] == a[i + 1];
}
""",
    )
    assert "o[i] = f8__operator_float(a[i]) == f8__operator_float(a[i + 1]);" in output


def test_a_comparison_operator_of_the_source_keeps_the_refusal(tmp_path):
    with pytest.raises(ValueError, match="selected operator is unknown"):
        translate(
            tmp_path,
            FLOAT8 + """
struct Other { float x; };
template <typename T> inline bool operator==(const Other a, const T b) { return a.x == float(b); }
kernel void k(device bool* o [[buffer(0)]], device const f8* a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[i] = a[i] == a[i + 1];
}
""",
        )


PAIR = """
template <typename T> struct acc { using type = T; };
template <> struct acc<half> { using type = float; };
template <typename T> using accum_t = typename acc<T>::type;
template <typename T, typename acc_t = accum_t<T>> struct Pair { acc_t value; long index; };
template <typename T, typename acc_t = accum_t<T>>
inline Pair<T, acc_t> make_pair(acc_t v, long i) { Pair<T, acc_t> r; r.value = v; r.index = i; return r; }
template <typename T, typename acc_t = accum_t<T>> struct MinOp {
  using pair_t = Pair<T, acc_t>;
  static pair_t get_init() { return make_pair<T, acc_t>(acc_t(9), 0); }
  pair_t operator()(pair_t a, pair_t b) { return a.value < b.value ? a : b; }
};
template <typename Op, typename acc_t> inline acc_t scan(Op op, acc_t x) { return op(x, Op::init); }
template <typename Op, typename T, typename acc_t>
inline Pair<T, acc_t> scan(Op op, Pair<T, acc_t> x) { Pair<T, acc_t> init = op.get_init(); return op(x, init); }
template <typename T>
kernel void k(device T* a [[buffer(0)]], device long* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  MinOp<T> op;
  using pair_t = Pair<T>;
  pair_t v = make_pair<T>(static_cast<accum_t<T>>(a[i]), i);
  pair_t s = scan(op, op(v, MinOp<T>::get_init()));
  a[i] = T(s.value);
  o[i] = s.index;
}
"""


@pytest.mark.parametrize("element, wide", [("half", "float"), ("int", "int")])
def test_a_default_argument_named_through_an_alias_is_one_type(tmp_path, element, wide):
    output = translate(
        tmp_path,
        PAIR + f"""
template [[host_name("h")]] kernel void k<{element}>(device {element}* a [[buffer(0)]], device long* o [[buffer(1)]], uint i [[thread_position_in_grid]]);
""",
    )
    # `Pair<T>`, `Pair<T, accum_t<T>>` and the pair of `make_pair<T, acc_t>` name one structure.
    names = set(re.findall(r"\bPair_\w+", output))
    assert len(names) == 1
    definition = output.split(f"struct {names.pop()} {{")[1].split("}")[0]
    assert f"{wide} value;" in definition


def test_an_unused_template_with_a_precise_function_is_left_out(tmp_path):
    output = translate(
        tmp_path,
        """
template <typename T> inline float unused(T x) { return 0.5 / ::metal::precise::sqrt(x); }
template <typename T> inline float used(T x) { return 0.5 / ::metal::precise::sqrt(x); }
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = used(a[i]); }
""",
    )
    assert "used_float(" in output and "unused" not in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_a_local_of_a_template_types_the_call_of_another(tmp_path, backend):
    output = translate(
        tmp_path,
        """
template <typename T> inline float inner(const T x) { return x * 3.0f; }
template <typename T> inline float outer(const T x) { return ::metal::exp(inner(x)); }
template <typename T> inline float order(const int n, const T input) { float x = n; return outer(x + 1) * input; }
kernel void k(device float* a [[buffer(0)]], constant int& n [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  a[i] = order(n, a[i]);
}
""",
        backend,
    )
    assert "inner_float(" in output and "inner_int" not in output


PAIR_SCAN = """
inline long simd_shuffle_and_fill_up(long d, long f, ushort n) {
  return as_type<long>(metal::simd_shuffle_and_fill_up(as_type<uint2>(d), as_type<uint2>(f), n));
}
template <typename T> struct Wide { using type = T; };
template <> struct Wide<half> { using type = float; };
template <typename T> using wide_t = typename Wide<T>::type;
template <typename Op, typename A> inline A simd_scan(Op op, A x) {
  for (int i = 1; i <= 16; i *= 2) { x = op(x, simd_shuffle_and_fill_up(x, Op::init, i)); }
  return x;
}
template <typename T, typename A = wide_t<T>> struct Pair { A value; long index; };
template <typename T, typename A = wide_t<T>> inline Pair<T, A> pair(A v, long i) {
  Pair<T, A> r; r.value = v; r.index = i; return r;
}
template <typename T, typename A>
inline Pair<T, A> simd_shuffle_and_fill_up(Pair<T, A> d, Pair<T, A> f, uint16_t n) {
  return pair<T, A>(simd_shuffle_and_fill_up(d.value, f.value, n), simd_shuffle_and_fill_up(d.index, f.index, n));
}
template <typename Op, typename T, typename A> inline Pair<T, A> simd_scan(Op op, Pair<T, A> x) {
  Pair<T, A> init = op.get_init();
  for (int i = 1; i <= 16; i *= 2) { x = op(x, simd_shuffle_and_fill_up(x, init, i)); }
  return x;
}
template <typename Op, typename T, typename A> inline Pair<T, A> simd_exclusive_scan(Op op, Pair<T, A> x) {
  return simd_shuffle_and_fill_up(simd_scan(op, x), op.get_init(), 1);
}
template <typename T, typename A = wide_t<T>> struct Sum {
  static constexpr constant A init = static_cast<A>(0);
  A operator()(A a, A b) { return a + b; }
};
template <typename T, typename A = wide_t<T>> struct Smallest {
  using pair_t = Pair<T, A>;
  static constexpr constant A first = static_cast<A>(
    metal::is_floating_point_v<T> ? metal::numeric_limits<T>::infinity() : metal::numeric_limits<T>::max());
  static pair_t get_init() { return pair<T, A>(first, 0); }
  pair_t operator()(pair_t a, pair_t b) { return a.value < b.value ? a : b; }
};
"""


@pytest.mark.parametrize("element, wide", [("half", "float"), ("int", "int")])
def test_scans_of_values_and_of_pairs_share_the_names_of_the_library(
    tmp_path, element, wide
):
    output = translate(
        tmp_path,
        PAIR_SCAN + f"""
template <typename T, typename Op>
kernel void least(device T* a [[buffer(0)]], device long* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {{
  Op op;
  using pair_t = typename Op::pair_t;
  pair_t values[4];
  threadgroup pair_t sums[32];
  values[0] = pair<T>(static_cast<wide_t<T>>(a[i]), i);
  sums[i % 32] = simd_exclusive_scan(op, values[4 - 4]);
  pair_t s = simd_scan(op, sums[i % 32]);
  a[i] = T(s.value);
  o[i] = s.index;
}}
template [[host_name("least_x")]] kernel void least<{element}, Smallest<{element}>>(
  device {element}* a [[buffer(0)]], device long* o [[buffer(1)]], uint i [[thread_position_in_grid]]);
""",
    )
    assert f"{wide} value;" in output
    # The scan of pairs shuffles the value with the library and the index with the source's overload.
    assert re.search(r"simd_shuffle_and_fill_up\(d\.value, f\.value, ", output)
    assert re.search(r"simd_shuffle_and_fill_up_\w+\(d\.index, f\.index, ", output)
    # The scan of values is never instantiated.
    assert "Op::init" not in output and "Op_u3a" not in output


def test_an_overload_for_an_unused_class_template_is_left_out(tmp_path):
    output = translate(
        tmp_path,
        PAIR_SCAN + """
kernel void total(device half* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Sum<half> op;
  a[i] = half(simd_scan(op, float(a[i])));
}
""",
    )
    assert "simd_shuffle_and_fill_up(x, 0" in output or "fill_up(x, " in output
    assert "get_init" not in output and "d.index" not in output


@pytest.mark.parametrize("member", ["infinity", "quiet_NaN", "epsilon"])
def test_an_integer_has_no_infinity(tmp_path, member):
    output = translate(
        tmp_path,
        f"""
kernel void k(device int* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
  a[i] += metal::numeric_limits<int>::{member}();
}}
""",
    )
    assert "a[i] += 0;" in output or "a[i] += int(0);" in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_an_array_parameter_without_an_address_space_deduces(tmp_path, backend):
    output = translate(
        tmp_path,
        """
template <typename T> struct Wide { using type = T; };
template <> struct Wide<half> { using type = float; };
template <typename T> using wide_t = typename Wide<T>::type;
template <typename T> T ratio(T x, const T table[], int last) {
  using acc = wide_t<T>;
  acc y = x;
  return static_cast<T>(table[last] * y);
}
template <typename T> T unused(T x) { using acc = wide_t<T>; acc y = x; return static_cast<T>(y); }
template <typename T> T outer(T x) {
  using acc = wide_t<T>;
  const acc table[3] = {1.5, 2.5, 3.5};
  return ratio(static_cast<acc>(x), table, sizeof(table) / sizeof(table[0]) - 1);
}
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) { a[i] = outer(a[i]); }
""",
        backend,
    )
    assert "ratio_float(" in output and "unused" not in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_a_method_constructs_a_type_its_struct_names_with_an_alias_template(
    tmp_path, backend
):
    output = translate(
        tmp_path,
        """
template <typename T> struct Pairs {};
template <> struct Pairs<float> { using type = float2; };
struct Polar {
  template <typename U> using result = typename Pairs<U>::type;
  template <typename T> result<T> operator()(const T a, const T b) { return result<T>(a * cos(b), a * sin(b)); }
};
kernel void k(device float2* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  Polar polar;
  a[i] = polar(a[i].x, a[i].y);
}
""",
        backend,
    )
    pair = "vec2" if backend == "opengl" else "float2"
    assert re.search(rf"return {pair}\(+a \* cos\(b\)", output)


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_a_policy_type_reaches_a_nested_helper(tmp_path, backend):
    output = translate(
        tmp_path,
        """
struct Zeros { static float apply(float c, int) { return c; } };
struct Border { static float apply(float c, int s) { return clamp(c, 0.0f, float(s - 1)); } };
template <typename Pad> static int2 pad2(float x, float y, int2 size) {
  return { static_cast<int>(Pad::apply(x, size.x)), static_cast<int>(Pad::apply(y, size.y)) };
}
template <typename Pad, typename T> static int cell(T x, int2 size) { int2 p = pad2<Pad>(x, 2.0, size); return p.x + p.y; }
kernel void k(device float* a [[buffer(0)]], constant int& mode [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if (mode == 1) a[i] = cell<Zeros>(a[i], int2(4, 4)); else a[i] = cell<Border>(a[i], int2(4, 4));
}
""",
        backend,
    )
    assert "pad2_Zeros" in output and "pad2_Border" in output
    assert "Pad::" not in output


@pytest.mark.parametrize("backend", ["metal", "directx"])
def test_a_helper_deduces_past_arguments_of_types_the_call_spells(tmp_path, backend):
    output = translate(
        tmp_path,
        """
template <typename T> struct Cell {};
template <> struct Cell<int> {
  using type = atomic<int>;
  static void add(device type* data, long at, int v) { atomic_fetch_add_explicit(data + at, v, memory_order_relaxed); }
};
template <typename T> using cell_t = typename Cell<T>::type;
struct Zeros { static float apply(float c, int) { return c; } };
template <typename T, typename I>
static void safe_add(device cell_t<T>* data, int2 at, vec<I, 2> stride, T delta) {
  if (at.x >= 0) Cell<T>::add(data, at.x * stride.x + at.y * stride.y, delta);
}
template <typename Pad, typename T, typename I>
static void add_at(device cell_t<T>* data, device const T* more, float x, vec<I, 2> stride, T delta) {
  int2 at = { static_cast<int>(Pad::apply(x, 4)), 0 };
  safe_add<T>(data, at, stride, delta + more[0]);
}
template <typename Pad, typename T, typename I>
kernel void k(device cell_t<T>* a [[buffer(0)]], device T* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  auto row = b + i * 2;
  vec<I, 2> stride = { 1, 2 };
  for (int j = 0; j < 2; ++j, row += 1) { add_at<Pad, T>(a, row, 1.0 + j, stride, b[i]); }
}
template [[host_name("h")]] kernel void k<Zeros, int, int>(
  device cell_t<int>* a [[buffer(0)]], device int* b [[buffer(1)]], uint i [[thread_position_in_grid]]);
""",
        backend,
    )
    assert "add_at_Zeros_int_int" in output and "safe_add_int_int" in output
