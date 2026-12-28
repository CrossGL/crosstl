"""Kernels that reduce with a structure that names its accumulator's type, as PyTorch's reductions do."""

import pytest

import crosstl
from crosstl.translator.codegen.array_utils import evaluate_literal_int_expression
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"
TARGETS = ("directx", "opengl", "vulkan", "slang")

ACCUMULATORS = """
enum Load { LOAD_VALUE, LOAD_NONZERO };
template <Load MODE, typename T, enable_if_t<MODE == LOAD_VALUE, bool> = true> float load(T v) { return float(v); }
template <Load MODE, typename T, enable_if_t<MODE == LOAD_NONZERO, bool> = true> uint load(T v) { return v != 0; }
template <typename TO, Load MODE> struct Sum {
  using acc_t = metal::conditional_t<MODE == LOAD_NONZERO, uint, TO>;
  static acc_t combine(acc_t a, acc_t b) { return a + b; }
  template <typename TI> static acc_t of(TI v) { return static_cast<acc_t>(load<MODE>(v)); }
};
template <typename OP, typename TA, typename TI, enable_if_t<(sizeof(TI) > 2), bool> = true>
inline uint first(device const TI* input, uint at, thread TA& acc) {
  acc = OP::combine(acc, OP::of(input[at]));
  return at + 1;
}
template <typename OP, typename TA, typename TI, enable_if_t<(sizeof(TI) <= 2), bool> = true>
inline uint first(device const TI* input, uint at, thread TA& acc) { return at; }
template <typename OP, typename TI, typename TO>
kernel void reduce(device TO* out [[buffer(0)]], device const TI* input [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
  using TA = typename OP::acc_t;
  metal::array<TA, 2> acc;
  for (uint j = 0; j < 2; j++) { acc[j] = TA(j); }
  uint next = first<OP>(input, i, acc[0]);
  out[i] = TO(OP::combine(acc[0], acc[1])) + TO(next);
}
template [[host_name("reduce_float")]] kernel void reduce<%s, float, float>(device float*, device const float*, uint);
"""

TYPED_CONSTANTS = """
template <typename T> inline T ceil_div(T a, T b) { return (a + b - 1) / b; }
template <typename T, uint WIDTH>
kernel void rows(device T* out [[buffer(0)]], device const T* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { out[i] = input[i] + T(ceil_div(i, WIDTH)); }
template [[host_name("rows_float")]] kernel void rows<float, 2>(device float*, device const float*, uint);
"""

# The T of the helper is int, the T of its caller is float.
ANOTHER_T = """
template <typename T> inline T half_of(T a, T b) { return a / b; }
template <typename T> inline T add_half(T a, int n) { return a + T(half_of(n, 2)); }
template <typename T>
kernel void rows(device T* out [[buffer(0)]], device const T* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) { out[i] = add_half(input[i], int(i)); }
template [[host_name("rows_float")]] kernel void rows<float>(device float*, device const float*, uint);
"""

SHARED_EXTENTS = """
constant constexpr uint LANES = 32;
template <typename T> static T last(threadgroup T* shared, T v) { shared[1] = v; return shared[1]; }
template <typename T, uint SIZE>
kernel void keep(device T* out [[buffer(0)]], device const T* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  threadgroup T shared[SIZE / LANES];
  out[i] = last(shared, input[i]);
}
template [[host_name("keep_float")]] kernel void keep<float, 1024>(device float*, device const float*, uint);
"""

# The size of the threadgroup array is a conversion, and the buffer is read as another type.
SHARED_SIZES = """
constant constexpr uint LANES = 32;
template <typename T> static T reduce(threadgroup T* data, T v, uint tid, uint tptg) {
  data[tid / LANES] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < (tptg + LANES - 1) / LANES) v = data[tid];
  return v;
}
kernel void quads(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                  uint tid [[thread_position_in_threadgroup]], uint tptg [[threads_per_threadgroup]],
                  uint i [[thread_position_in_grid]]) {
  threadgroup float shared[uint(1024) / LANES];
  device const float4* row = reinterpret_cast<device const float4*>(input);
  out[i] = reduce(shared, row[0][i & 3], tid, tptg);
}
"""

# `int8_t` is not `char`: each has a specialization of its own.
CHAR_OR_INT8 = """
namespace detail {
template <typename T> struct Wide { using type = T; };
template <> struct Wide<int8_t> { using type = int; };
template <> struct Wide<char> { using type = float; };
}
template <typename T> using wide_t = typename detail::Wide<T>::type;
template <typename T, enable_if_t<is_same_v<T, float> || is_same_v<T, int>, bool> = true>
inline T to(float v) { return static_cast<T>(v); }
template <typename T> struct Half {
  using acc_t = wide_t<T>;
  static inline acc_t load(float v) { return to<acc_t>(v); }
  static inline float combine(acc_t a) { return float(a / 2); }
};
template <typename OP>
kernel void rows(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  typename OP::acc_t v = OP::load(input[i]);
  out[i] = OP::combine(v);
}
template [[host_name("rows_t")]] kernel void rows<Half<%s>>(device float*, device const float*, uint);
"""

VECTOR_MEMBERS = """
namespace detail {
template <typename T> struct Wide { using type = T; };
template <> struct Wide<::metal::vec<half, 2>> { using type = ::metal::vec<float, 2>; };
}
template <typename T, enable_if_t<is_same_v<T, float2>, bool> = true> inline T one(int v) { return T(v, 0); }
template <typename T> inline T add(threadgroup T* data, T v) { data[0] = v; return data[0] + T(1); }
template <typename T>
kernel void rows(device float* out [[buffer(0)]], device const float* input [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
  using TA = typename detail::Wide<T>::type;
  threadgroup TA shared[1];
  out[i] = input[i] + add(shared, one<typename detail::Wide<T>::type>(1)).x;
}
template [[host_name("rows_half2")]] kernel void rows<half2>(device float*, device const float*, uint);
"""

# The type of the third argument deduces nothing: it is a member of an instance.
MEMBER_ARGUMENTS = """
namespace c { namespace m {
template <typename T> struct Sums {};
template <> struct Sums<float> {
  using type = ::metal::atomic<float>;
  static void add(device type* s, uint i, float v) { atomic_fetch_add_explicit(s + i, v, memory_order_relaxed); }
};
template <> struct Sums<int> {
  using type = ::metal::atomic<int>;
  static void add(device type* s, uint i, int v) { atomic_fetch_add_explicit(s + i, v, memory_order_relaxed); }
};
template <> struct Sums<short> {
  using type = ::metal::atomic<int>;
  static void add(device type* s, uint i, short v) { atomic_fetch_add_explicit(s + i, int(v), memory_order_relaxed); }
};
template <typename T> using sums_t = typename Sums<T>::type;
} }
using namespace c::m;
template <typename T, typename I>
void tally(device const T* input, device const I* order, device sums_t<T>* sums, uint i) { Sums<T>::add(sums, i, input[i]); }
template <typename T, typename I>
kernel void count(device sums_t<T>* out [[buffer(0)]],
                  device const T* input [[buffer(1)]], device const I* order [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) { tally(input, order, out, i); Sums<T>::add(out, i, input[i]); }
template [[host_name("count_short")]] kernel void count<short, uint>(device sums_t<short>*, device const short*, device const uint*, uint);
"""

VALUES = [4.0, 0.0, 2.0, 3.0]
PROGRAMS = {
    "sum": (ACCUMULATORS % "Sum<float, LOAD_VALUE>", [6.0, 3.0, 6.0, 8.0]),
    "count": (ACCUMULATORS % "Sum<float, LOAD_NONZERO>", [3.0, 3.0, 5.0, 6.0]),
    "typed constant": (TYPED_CONSTANTS, [4.0, 1.0, 3.0, 5.0]),
    "another type of the same name": (ANOTHER_T, [4.0, 0.0, 3.0, 4.0]),
    "vector member type": (VECTOR_MEMBERS, [6.0, 2.0, 4.0, 5.0]),
    "specialized for char": (CHAR_OR_INT8 % "char", [2.0, 0.0, 1.0, 1.5]),
    "specialized for int8_t": (CHAR_OR_INT8 % "int8_t", [2.0, 0.0, 1.0, 1.0]),
    "converted size of shared memory": (SHARED_SIZES, VALUES),
    "extent of shared memory": (SHARED_EXTENTS, VALUES),
}


@pytest.mark.parametrize("target", (*TARGETS, "metal"))
@pytest.mark.parametrize("name", PROGRAMS)
def test_reductions_translate(tmp_path, name, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + PROGRAMS[name][0])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "acc_t" not in code


@pytest.mark.parametrize("target", sorted(set(TARGETS) & set(VALUE_TARGETS)))
@pytest.mark.parametrize("name", PROGRAMS)
def test_reductions_give_the_values_of_metal(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    buffers = [("f", [0.0] * 4), ("f", VALUES)]
    out = kernel_values(tmp_path, HEAD + source, target, buffers, 4)[0]
    assert list(out) == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression, value",
    [
        ("uint(1024) / 32", 32),
        ("uint(3) * 2u + 1", 7),
        ("uint(1) - 2", None),
        ("uint(3000000000) + uint(3000000000)", None),
        ("uint(1) << 40", None),
    ],
)
def test_unsigned_extents_have_a_value_unless_they_wrap(expression, value):
    program = crosstl.translator.parse(
        f"shader S {{ void f() {{ float a[{expression}]; }} }}"
    )
    sizes = [
        node.var_type.size
        for node in program.walk()
        if getattr(node, "name", None) == "a"
    ]
    assert [evaluate_literal_int_expression(size) for size in sizes] == [value]


@pytest.mark.parametrize("target", (*TARGETS, "metal"))
def test_a_member_type_deduces_nothing(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEAD + MEMBER_ARGUMENTS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert target == "vulkan" or "tally_short_uint" in code
