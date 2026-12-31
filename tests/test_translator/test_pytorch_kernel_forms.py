"""Forms of PyTorch's Metal kernels that SPIR-V, WGSL and Slang output takes, with the values they compute."""

from __future__ import annotations

import math
import random
import struct

import pytest

import crosstl
from crosstl.translator.codegen.binding_ranges import BindingRanges
from tests.test_translator.test_memory_views import _results

TARGETS = ("vulkan", "wgsl", "slang")
METAL = "#include <metal_stdlib>\nusing namespace metal;\n"


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _floats(words):
    return [struct.unpack("<f", struct.pack("<I", word))[0] for word in words]


def _translate(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


# A structure in a buffer whose members are written through pointers, and a name that ``typedef`` gives an instance.
MESSAGES = METAL + """
struct Message { uint line; char file[8]; };
struct Messages { metal::atomic<unsigned int> count; Message message[4]; };
uint copy(device char* dst, constant const char* src, unsigned size) {
  uint i = 0;
  while (src[i] != 0 && i < size - 1) { dst[i] = src[i]; i++; }
  dst[i] = 0;
  return i;
}
void report(device Messages* all, constant char* file, int line) {
  const auto index = atomic_fetch_add_explicit(&all->count, 1, memory_order_relaxed);
  if (index >= 4) return;
  device auto* message = &all->message[index];
  copy(message->file, file, 8);
  message->line = line;
}
kernel void run(constant char* text [[buffer(0)]], device Messages* all [[buffer(1)]]) { report(all, text, 7); }
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_helper_fills_a_member_of_a_record_with_atomics(tmp_path, target):
    text = int.from_bytes(b"ab\0\0", "little")
    result = _results(tmp_path, target, MESSAGES, ".metal", [[text, 0], [0] * 13])
    assert result[1][:3] == [1, 7, text]


ALIASED = METAL + """
template <typename T> struct Params { T a; T b; };
typedef Params<float> Params_float;
template <typename T, typename P>
kernel void run(device T* o [[buffer(0)]], constant P& p [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[i] = o[i] * p.a + p.b;
}
template [[host_name("run_float")]] kernel void run<float, Params_float>(device float*, constant Params_float&, uint);
"""


@pytest.mark.parametrize("target", [*TARGETS, "directx", "opengl"])
def test_an_alias_may_have_the_name_of_the_structure_it_instantiates(tmp_path, target):
    assert "Params_float" in _translate(tmp_path, ALIASED, target) or target == "opengl"


CONSTANT_ARRAYS = METAL + """
struct Pair { float2 a; float3 b; };
inline float line(int i, constant array<float, 3>& v) { return v[0] + v[1] * float(i) - v[2]; }
inline float sum(array<float, 3> v) { return v[0] + v[1] + v[2]; }
kernel void run(device float* o [[buffer(0)]], constant array<float, 3>& v [[buffer(1)]],
                constant Pair (&w)[2] [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  array<float, 3> c = v;
  c[1] += 1;
  o[0] = line(2, v);
  o[1] = w[1].b.y;
  o[2] = sum(v);
  o[3] = sum(c);
  o[4] = float(v.size());
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_arrays_in_the_constant_address_space_keep_their_stride(tmp_path, target):
    values = [_word(value) for value in (10.0, 20.0, 3.0)]
    pairs = [_word(float(index)) for index in range(16)]
    result = _results(
        tmp_path, target, CONSTANT_ARRAYS, ".metal", [[0] * 5, values, pairs]
    )
    assert _floats(result[0]) == [47.0, 13.0, 33.0, 34.0, 3.0]


SCALARS = METAL + """
static inline void increment(device float* o, long n) { o[n] += 1; }
static inline long product(long a, uint b) { return a * b; }
kernel void run(device float* o [[buffer(0)]], constant long* sizes [[buffer(1)]],
                constant uint& dim [[buffer(2)]], constant long& offset [[buffer(3)]]) {
  increment(o + offset, sizes[dim]);
  o[dim] += float(product(offset, dim));
  uint2 v(dim, 5);
  o[v.y] = min(offset, long(dim));
  o[clamp(dim, 2u, 3u)] = 4;
}
"""


def test_references_to_constant_scalars_are_arguments_and_indices(tmp_path):
    source = _translate(tmp_path, SCALARS, "slang")
    assert "sizes[uint(dim)]" in source or "sizes.Load(uint(dim))" in source


@pytest.mark.parametrize("target", TARGETS)
def test_constant_scalars_index_buffers(tmp_path, target):
    result = _results(
        tmp_path, target, SCALARS, ".metal", [[0] * 6, [2, 0, 1, 0], [1], [3, 0]]
    )
    assert _floats(result[0]) == [0.0, 3.0, 4.0, 0.0, 1.0, 1.0]


UNREAD = METAL + """
template <typename T>
kernel void run(device float* o [[buffer(0)]], device const T* g [[buffer(1)]], constant void* c [[buffer(2)]]) {
  if (!is_same_v<T, void>) o[1] = 2;
  o[0] = 3;
}
template [[host_name("plain")]] kernel void run<void>(device float*, device const void*, constant void*);
"""


@pytest.mark.parametrize("target", TARGETS)
def test_buffers_of_no_type_stay_bindings(tmp_path, target):
    result = _results(tmp_path, target, UNREAD, ".metal", [[0, 0], [1], [1]])
    assert _floats(result[0]) == [3.0, 0.0]


LANES = METAL + """
template <typename T> void put(device uint* p, uint offset, T value) {
  union { uint i; T t[4]; } word;
  word.i = p[offset / 4];
  word.t[offset & 3] = word.t[offset & 3] || value;
  p[offset / 4] = word.i;
}
kernel void run(device uint* o [[buffer(0)]]) { put<bool>(o, 1, true); put<uchar>(o, 6, 1); }
"""


@pytest.mark.parametrize("target", TARGETS)
def test_unions_of_a_word_and_booleans(tmp_path, target):
    result = _results(tmp_path, target, LANES, ".metal", [[0x01000000, 0]])
    assert result[0] == [0x01000100, 0x00010000]


WIDE_STEPS = METAL + """
kernel void run(device int* o [[buffer(0)]], device long* w [[buffer(1)]]) {
  long c = w[0];
  int a[4] = {0, 0, 0, 0};
  if (o[0] == 0) a[c++] = 5;
  a[c++] = 7;
  a[--c] += 2;
  long d = c-- + 1;
  auto e = w[2];
  long f = ++e;
  o[0] = a[0]; o[1] = a[1]; o[2] = int(c); o[3] = int(d); o[4] = int(f);
  w[1] = c++;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_increments_of_long_integers_have_values(tmp_path, target):
    result = _results(
        tmp_path, target, WIDE_STEPS, ".metal", [[0] * 5, [0, 0, 9, 9, 8, 0]]
    )
    assert result[0] == [5, 9, 0, 2, 9]
    assert result[1][2:4] == [0, 0]


SELF = METAL + """
struct Leaky {
  float slope;
  template <typename T> T operator()(const T self, const T g) { return self > T(0) ? g : g * T(slope); }
  float plain(float value) { float self = value + 1; return self * slope; }
};
kernel void run(device float* x [[buffer(0)]]) {
  Leaky f;
  f.slope = 0.5;
  x[0] = f(x[0], 2.0f);
  x[1] = f(x[1], 2.0f);
  x[2] = f.plain(x[2]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_member_functions_may_name_a_value_self(tmp_path, target):
    values = [_word(value) for value in (1.0, -1.0, 5.0)]
    result = _results(tmp_path, target, SELF, ".metal", [values])
    assert _floats(result[0]) == [2.0, 1.0, 3.0]


EXCHANGE = METAL + """
kernel void run(device atomic_uint* o [[buffer(0)]], device const float* v [[buffer(1)]]) {
  uint old = atomic_load_explicit(o, memory_order_relaxed);
  uint next;
  do {
    next = as_type<uint>(as_type<float>(old) + v[0]);
  } while (!atomic_compare_exchange_weak_explicit(o, &old, next, memory_order_relaxed, memory_order_relaxed));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_loop_ends_with_a_compare_exchange(tmp_path, target):
    result = _results(
        tmp_path, target, EXCHANGE, ".metal", [[_word(2.0)], [_word(3.0)]]
    )
    assert _floats(result[0]) == [5.0]


GROUPED = """shader S {
  buffer float a[];
  compute {
    @numthreads(1,1,1)
    void main(uvec3 g @gl_GlobalInvocationID) {
      a[0] = a[1] + (a[2] + a[3]);
      a[4] = a[1] * (a[2] * a[3]);
    }
  }
}"""


def test_slang_keeps_the_order_of_sums_and_products(tmp_path):
    # (1e8 + -1e8) + 1 is 1 and 1e8 + (-1e8 + 1) is 0: floating-point sums have an order.
    source = _translate(tmp_path, GROUPED, "slang", ".cgl")
    assert "+ (" in source and "* (" in source
    values = [_word(value) for value in (0.0, 1e8, -1e8, 1.0, 0.0)]
    assert _floats(_results(tmp_path, "slang", GROUPED, ".cgl", [values])[0])[0] == 0.0


OPEN_ENDS = """RWStructuredBuffer<float> a;
float pick(int t) { switch (t) { case 0: return 1; case 1: return 2; } }
float first(int t) { while (true) { if (t++ > 4) return 1; } }
[numthreads(1,1,1)] void main(uint3 g : SV_DispatchThreadID) { a[0] = pick(int(a[1])) + first(3); }
"""


def test_slang_functions_whose_end_is_reached_return_a_value(tmp_path):
    assert "return {};" in _translate(tmp_path, OPEN_ENDS, "slang", ".slang")
    result = _results(tmp_path, "slang", OPEN_ENDS, ".slang", [[0, _word(1.0)]])
    assert _floats(result[0])[0] == 3.0


SUBSCRIPTS = METAL + """
template <typename T> struct Range {
  T first; T indices[3];
  Range(T x) { first = x; indices[0] = x; indices[1] = x + 1; indices[2] = x + 2; }
  T operator[](T i) const { return indices[i]; }
};
template <typename T> kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  const Range<T> r(o[0]);
  const auto twice = r[1] * 2;
  o[i] = r[2] + twice;
}
template [[host_name("run_int")]] kernel void run<int>(device int*, uint);
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_subscript_operator_becomes_one_function(tmp_path, target):
    assert _results(tmp_path, target, SUBSCRIPTS, ".metal", [[4]])[0] == [16]


BYTES = METAL + """
template <typename T> static void fill(device T* p, uint n, T value) { for (uint i = 0; i < n; i++) p[i] = value; }
kernel void run(device void* o [[buffer(0)]], constant uint& size [[buffer(1)]]) {
  switch (size) {
    case 1: fill((device uchar*)o + 1, 2, uchar(7)); break;
    case 4: fill((device uint*)o, 2, 9u); break;
  }
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "size, expected", [(1, [0x00070700, 0]), (4, [9, 9])], ids=["bytes", "words"]
)
def test_buffers_of_no_type_are_written_as_the_kernel_casts_them(
    tmp_path, target, size, expected
):
    result = _results(tmp_path, target, BYTES, ".metal", [[0, 0], [size]])
    assert result[0] == expected


ORDERED = METAL + """
kernel void run(device uint* bits [[buffer(0)]], device int* o [[buffer(1)]]) {
  bfloat v[2] = {as_type<bfloat>(ushort(bits[0])), as_type<bfloat>(ushort(bits[0] >> 16))};
  o[0] = isunordered(v[0], v[1]);
  o[1] = isordered(v[0], v[0]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_comparisons_of_small_floats_with_no_order(tmp_path, target):
    result = _results(tmp_path, target, ORDERED, ".metal", [[0x7FC03F80], [5, 5]])
    assert result[1] == [1, 1]


NAMESPACED = METAL + """
namespace lib {
struct Scale { template <typename T> T operator()(T v) { return v * T(2); } };
template <typename T> T first(T v) { return v + T(1); }
}
using namespace lib;
template <typename T, typename F> kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  F f;
  o[i] = f(first(o[i]));
}
template [[host_name("scale_float")]] kernel void run<float, Scale>(device float*, uint);
"""


@pytest.mark.parametrize("target", TARGETS)
def test_the_first_function_of_a_namespace_has_a_return_type(tmp_path, target):
    result = _results(tmp_path, target, NAMESPACED, ".metal", [[_word(2.0)]])
    assert _floats(result[0]) == [6.0]


LOOPS = METAL + """
constant constexpr float step = numeric_limits<float>::epsilon();
static float count(float limit) { for (int i = 0;; i++) { if (i > limit) return i + step; } }
static float fold(bool a, bool b) {
  bool sum = false;
  sum += a;
  sum += b;
  bool product = a;
  product *= b;
  return sum + 2 * product;
}
kernel void run(device float* o [[buffer(0)]]) {
  o[1] = fold(o[0] > 0, o[0] > 1);
  o[2] = fold(o[0] > 0, o[0] > 9);
  o[0] = count(o[0]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_endless_loops_and_sums_of_booleans(tmp_path, target):
    result = _results(tmp_path, target, LOOPS, ".metal", [[_word(4.0), 0, 0]])
    assert _floats(result[0]) == [5.0, 3.0, 1.0]


STARTS = METAL + """
constant int rank = 3;
template <typename T> void locate(T index, thread T at[rank], constant int* sizes) {
  for (int i = 0; i < rank; i++) { at[i] = index % T(sizes[i]); index /= T(sizes[i]); }
}
kernel void run(device int* o [[buffer(0)]], constant int* sizes [[buffer(1)]]) {
  int at[rank];
  locate(o[0], &at[0], sizes);
  for (int i = 0; i < rank; i++) o[i] = at[i];
}
"""


@pytest.mark.parametrize("target", [*TARGETS, "opengl"])
def test_an_array_may_be_passed_by_its_first_element(tmp_path, target):
    result = _results(tmp_path, target, STARTS, ".metal", [[23, 0, 0], [2, 3, 5]])
    assert result[0] == [1, 2, 3]


BROADCAST = METAL + """
void share(device const int* v, uint tid, threadgroup uint* info, thread uint& n) {
  if (tid == 0) { info[0] = v[0]; info[1] = 9; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  n = info[0];
  int k = int(info[1]);
  n += k - 9;
}
kernel void run(device const int* v [[buffer(0)]], device uint* o [[buffer(1)]],
                uint tid [[thread_index_in_threadgroup]]) {
  threadgroup uint info[2];
  threadgroup uint seen[64];
  uint n;
  share(v, tid, info, n);
  uint total = 0;
  for (uint i = 0; i < n; i++) {
    seen[tid] = tid + i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total += seen[0];
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  o[tid] = total;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_value_read_behind_a_barrier_may_steer_the_next(tmp_path, target):
    result = _results(tmp_path, target, BROADCAST, ".metal", [[4], [0]])
    assert result[1] == [6]


OVERLOADS = METAL + """
inline uint64_t next(uint64_t v, uint16_t d) {
  return as_type<uint64_t>(simd_shuffle_and_fill_up(as_type<uint2>(v), as_type<uint2>(v), d)) + 1;
}
inline int64_t next(int64_t v, uint16_t d) { return v - d; }
inline float next(float v, uint16_t d) { return v + d; }
kernel void run(device long* s [[buffer(0)]], device ulong* u [[buffer(1)]], device float* f [[buffer(2)]]) {
  s[0] = next(s[0], 2);
  u[0] = next(u[0], 0);
  f[0] = fmax(next(fabs(f[0]), 1), fabs(f[1]));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_overloads_for_both_signs_of_64_bits(tmp_path, target):
    floats = [_word(-4.0), _word(-3.0)]
    result = _results(
        tmp_path, target, OVERLOADS, ".metal", [[1, 0], [0xFFFFFFFF, 6], floats]
    )
    assert result[0] == [0xFFFFFFFF, 0xFFFFFFFF]
    assert result[1] == [0, 7]
    assert _floats(result[2])[0] == 5.0


SIZED_PARAMETERS = METAL + """
inline long far(uint2 at, constant const long strides[2]) { return at.x * strides[1] + at.y * strides[0]; }
inline long place(uint2 at, constant const long strides[2]) { return far(at, strides) + 1; }
kernel void run(device uint* o [[buffer(0)]], constant const long* strides [[buffer(1)]]) {
  o[0] = uint(place(uint2(3, 5), strides));
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_constant_pointer_reaches_parameters_with_a_size(tmp_path, target):
    result = _results(
        tmp_path, target, SIZED_PARAMETERS, ".metal", [[0], [100, 0, 7, 0]]
    )
    assert result[0] == [522]


COMPARED_BOOLS = METAL + """
inline uint order(bool a, bool b) { return (a < b ? 1 : 0) + (a >= b ? 2 : 0) + (a > b ? 4 : 0) + (a <= b ? 8 : 0); }
kernel void run(device uint* v [[buffer(0)]], device uint* o [[buffer(1)]]) {
  for (uint i = 0; i < 4; i++) o[i] = order(v[i / 2] > 1, v[i % 2] > 1);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_bools_are_compared_as_numbers(tmp_path, target):
    result = _results(tmp_path, target, COMPARED_BOOLS, ".metal", [[1, 2], [0] * 4])
    assert result[1] == [10, 9, 6, 10]


COMPLEX_TO_NUMBER = METAL + """
struct complex64_t {
  float real;
  float imag;
  constexpr complex64_t(float r, float i) : real(r), imag(i) {}
  constexpr operator float() const thread { return real; }
};
template <typename U, typename T> inline U cast_to(T value) { return static_cast<U>(value); }
kernel void run(device float* v [[buffer(0)]], device float* o [[buffer(1)]]) {
  complex64_t held(v[0], v[1]);
  o[0] = cast_to<half>(held);
  o[1] = float(cast_to<bfloat>(held));
  o[2] = cast_to<int>(held);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_template_converts_a_complex_number_to_its_real_part(tmp_path, target):
    values = [[_word(2.5), _word(7.0)], [0, 0, 0]]
    result = _results(tmp_path, target, COMPLEX_TO_NUMBER, ".metal", values)
    assert _floats(result[1]) == [2.5, 2.5, 2.0]


STEPS = METAL + """
constant int steps [[function_constant(0)]];
constant int count = is_function_constant_defined(steps) ? steps : 2;
template <typename T> struct Traits {};
template <> struct Traits<float> { using scalar = float; };
template <typename T, int N = 4> struct Table {
  using pair = vec<typename Traits<T>::scalar, 2>;
  threadgroup pair* held;
  void add(uint at, float v) const { held[at] += pair(v, 1); }
};
inline void pass(uint tid, int n, threadgroup float2* held) {
  Table<float> table{held};
  for (int s = 0; s < n; s++) {
    table.add((tid + s) % 4, 1.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}
kernel void run(device uint* v [[buffer(0)]], device float* o [[buffer(1)]],
                uint tid [[thread_position_in_threadgroup]]) {
  threadgroup float2 held[4];
  for (uint i = 0; i < 4; i++) held[i] = float2(0);
  if (tid >= v[0]) return;
  pass(tid, count, held);
  o[0] = held[0].x + held[1].x;
  o[1] = __builtin_ctz(v[1]) + __builtin_clz(v[1]) * 100 + __builtin_popcount(v[1]) * 10000 + __builtin_ctz(8);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_steps_of_a_helper_behind_an_early_return(tmp_path, target):
    result = _results(tmp_path, target, STEPS, ".metal", [[1, 0x50], [0, 0]])
    assert _floats(result[1]) == [2.0, 22507.0]


PRECISE = METAL + """
kernel void run(device float* a [[buffer(0)]], device float* b [[buffer(1)]], device float* o [[buffer(2)]]) {
  for (uint k = 0; k < 64; k++) {
    o[k] = precise::log(a[k]);
    o[k + 64] = precise::pow(a[k], b[k]);
    o[k + 128] = precise::exp(b[k] * 10.0f);
  }
}
"""


def test_precise_functions_have_the_same_bits_on_every_target(tmp_path):
    generator = random.Random(1)
    bases = [_word(math.exp(generator.uniform(-80, 80))) for _ in range(64)]
    powers = [_word(generator.uniform(-6, 6)) for _ in range(64)]
    expected, *others = (
        _results(tmp_path, target, PRECISE, ".metal", [bases, powers, [0] * 192])[2]
        for target in TARGETS
    )
    assert others == [expected, expected]


def test_the_ranges_of_bindings():
    generator = random.Random(5)
    for _ in range(200):
        ranges, taken = BindingRanges(), set()
        for _ in range(12):
            start = generator.randrange(30)
            end = start + generator.randrange(4)
            expected = [item for item in ranges if item[0] <= end and start <= item[1]]
            assert ranges.overlapping(start, end) == expected
            free = start
            while taken & {free, free + 1}:
                free += 1
            assert ranges.first_free(start, 2) == free
            taken.update(range(start, end + 1))
            ranges.append((start, end, "name"))
    assert ranges.first_free(0, None) == max(taken) + 1
    ranges.append((40, None, "rest"))
    assert ranges.first_free(41, 1) is None


# PyTorch's metal/utils.h, which ScanKernel.metal includes without a call of the function.
UNCALLED = METAL + """
inline void copy_bytes(device uchar* dst, device const uchar* src, uint n) {
  const uint align = (reinterpret_cast<ulong>(dst) | reinterpret_cast<ulong>(src)) & 15;
  if (align == 0) {
    for (uint i = 0; i < n; i += 4) *reinterpret_cast<device uint*>(dst + i) = *reinterpret_cast<device const uint*>(src + i);
  }
}
kernel void run(const device uint* in [[buffer(0)]], device uint* o [[buffer(1)]]) { o[0] = in[1]; }
"""


@pytest.mark.parametrize("target", [*TARGETS, "directx"])
def test_an_uncalled_helper_that_reads_addresses_is_left_out(tmp_path, target):
    assert "copy_bytes" not in _translate(tmp_path, UNCALLED, target)


# ScanKernel's look-back reads the sums of a tile or the finished ones, whichever its status says.
CHOSEN_ATOMICS = METAL + """
kernel void run(device atomic_uint* status [[buffer(0)]], device atomic_uint* sums [[buffer(1)]],
                device atomic_uint* finished [[buffer(2)]], device uint* o [[buffer(3)]]) {
  for (uint look = 0; look < 3; look++) {
    uint st = atomic_load_explicit(&status[look], memory_order_relaxed);
    device atomic_uint* slot = (st == 2u) ? finished : sums;
    o[look] = as_type<uint>(as_type<float>(atomic_load_explicit(&slot[look + 1], memory_order_relaxed)));
  }
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_an_atomic_read_through_a_pointer_into_one_of_two_buffers(tmp_path, target):
    values = [[2, 1, 2], [10, 11, 12, 13], [20, 21, 22, 23], [0] * 3]
    found = _results(tmp_path, target, CHOSEN_ATOMICS, ".metal", values)
    assert found[3] == [21, 12, 23]
