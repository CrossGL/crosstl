"""Templates, constants and library calls of the kind that PyTorch's ScanKernel, LinearAlgebra and UnaryKernel hold.

Each program is small, and its values are worked out here as Metal defines them.
"""

import math
import re

import pytest

import crosstl
from crosstl.backend.Metal.array_prefix_arguments import MetalArrayPrefixError
from tests.kernel_value_helpers import kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
VALUE_TARGETS = ["vulkan", "directx", "opengl", "slang"]


def _translate(tmp_path, source, target):
    path = tmp_path / "kernels.metal"
    path.write_text(source)
    return crosstl.translate(str(path), target, source_backend="metal")


# A member's initial value names a template with constraints, which only the concrete structure brings in.
CONSTRAINED_INITIAL_VALUE = HEADER + """
template <typename T> struct is_pair : metal::false_type {};
template <> struct is_pair<float2> : metal::true_type {};
template <typename T> constexpr constant bool is_pair_v = is_pair<T>::value;
template <typename T, ::metal::enable_if_t<!is_pair_v<T>, bool> = true>
constexpr T start(int v) { return static_cast<T>(v); }
template <typename T, ::metal::enable_if_t<is_pair_v<T>, bool> = true>
constexpr T start(int v) { return T(static_cast<float>(v), 1.0f); }
template <typename T, typename A = T>
struct Sum {
    static constexpr constant A init = start<A>(3);
    A operator()(A a, A b) { return a + b; }
};
template <typename Op, typename A> inline A from_start(Op op, A x) { return op(Op::init, x); }
template <typename T, typename U> inline T groups(T n, U size) { return (n + size - 1) / size; }
template <typename T, int N, typename A = T> inline void load(thread A (&values)[N], const device T* in) {
    for (int k = 0; k < N; k++) { values[k] = static_cast<A>(in[k]); }
}
template <typename T, typename Op, int N, typename A = T>
inline A scan_to(const device T* in, uint count) {
    Op op;
    A s = Op::init;
    for (uint k = 0; k < groups(count, 1u); ++k) {
        A values[N];
        load<T, N>(values, in + k);
        s = k == 0 ? from_start(op, values[0]) : op(s, values[0]);
    }
    return s;
}
template <typename T, typename Op, int N>
kernel void scan(const device T* in [[buffer(0)]], device T* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    out[i] = scan_to<T, Op, N>(in, i + 1);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("kind", ["float", "float2"])
def test_an_initial_value_of_a_structure_template_calls_a_constrained_template(
    tmp_path, target, kind
):
    source = CONSTRAINED_INITIAL_VALUE + (
        f'template [[host_name("scan_it")]] kernel void scan<{kind}, Sum<{kind}>, 1>'
        f"(const device {kind}*, device {kind}*, uint);\n"
    )
    buffers = [("f", [1, 2, 3, 4, 5, 6, 7, 8]), ("f", [0] * 8)]
    count = 8 if kind == "float" else 4
    values = kernel_values(tmp_path, source, target, buffers, count)
    expected = (
        [4, 6, 9, 13, 18, 24, 31, 39]
        if kind == "float"
        else [4, 3, 7, 7, 12, 13, 19, 21]
    )
    assert list(values[1]) == expected


# ``typename Op::pair_t`` has to be known as a ``Pair`` before an overload of ``scan_all`` can be chosen.
PAIR_OVERLOADS = HEADER + """
template <typename T, typename A = T> struct Pair { A value; int index; };
template <typename T, typename A = T> inline Pair<T, A> pair_of(A v, int i) {
    Pair<T, A> r; r.value = v; r.index = i; return r;
}
template <typename Op, typename A> inline A scan_all(Op op, A x) {
    for (int i = 1; i <= 2; i *= 2) { x = op(x, Op::init + A(i)); }
    return x;
}
template <typename Op, typename T, typename A> inline Pair<T, A> scan_all(Op op, Pair<T, A> x) {
    Pair<T, A> init = op.get_init();
    for (int i = 1; i <= 2; i *= 2) { x = op(x, init); }
    return x;
}
template <typename Op, typename A> inline A before(Op op, A x) { return scan_all(op, x) + Op::init; }
template <typename Op, typename T, typename A> inline Pair<T, A> before(Op op, Pair<T, A> x) {
    Pair<T, A> r = scan_all(op, x); r.index += op.get_init().index; return r;
}
template <typename T, typename A = T> struct Max {
    using pair_t = Pair<T, A>;
    static pair_t get_init() { return pair_of<T, A>(A(2), 7); }
    pair_t operator()(pair_t a, pair_t b) { if (a.value >= b.value) { return a; } return b; }
};
template <typename T, typename Op>
kernel void scan(const device T* in [[buffer(0)]], device T* out [[buffer(1)]],
                 uint i [[thread_position_in_grid]]) {
    Op op;
    using P = typename Op::pair_t;
    P p = pair_of<T, T>(in[i], int(i));
    P q = before(op, p);
    out[i] = q.value * T(100) + T(q.index);
}
template [[host_name("scan_max")]] kernel void scan<float, Max<float>>(const device float*, device float*, uint);
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_alias_member_of_an_instance_chooses_the_overload(tmp_path, target):
    buffers = [("f", [1, 5, 2, 0]), ("f", [0] * 4)]
    values = kernel_values(tmp_path, PAIR_OVERLOADS, target, buffers, 4)
    # The value and index of the larger pair, (2, 7) or the thread's own, and 7 more on the index.
    assert list(values[1]) == [214, 508, 209, 214]


# ``at`` reads three of the elements, and its caller has a longer array.
LONGER_ARRAYS = HEADER + """
inline ulong at(uint p, constant array<ulong2, 3>& s) { return p * s[0].x + s[2].y; }
inline ulong twice(uint p, constant array<ulong2, 3>& s) { return at(p, s) + s[1].x; }
kernel void run(device float* o [[buffer(0)]], constant array<ulong2, 4>& four [[buffer(1)]],
                constant array<ulong2, 3>& three [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    o[at(i, reinterpret_cast<constant array<ulong2, 3>&>(four))] =
        float(twice(i, reinterpret_cast<constant array<ulong2, 3>&>(four)) * 100ul + twice(i, three));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "directx", "opengl"])
def test_a_helper_takes_the_front_of_a_longer_array(tmp_path, target):
    buffers = [
        ("f", [0] * 4),
        ("Q", [2, 0, 5, 0, 0, 1, 9, 9]),
        ("Q", [3, 0, 1, 0, 0, 4]),
    ]
    values = kernel_values(tmp_path, LONGER_ARRAYS, target, buffers, 2)
    # Thread 0 writes element 1, thread 1 element 3: (2i + 1 + 5) * 100 + (3i + 4 + 1).
    assert list(values[0]) == [0, 605, 0, 808]


@pytest.mark.parametrize("target", ["metal", "vulkan", "directx", "opengl", "slang"])
def test_the_longer_array_gets_a_helper_of_its_own(tmp_path, target):
    code = _translate(tmp_path, LONGER_ARRAYS, target)
    assert "reinterpret_cast" not in code
    if target != "vulkan":
        assert "at_4" in code and "twice_4" in code


def test_a_longer_array_than_the_source_has_is_refused(tmp_path):
    source = LONGER_ARRAYS.replace(
        "constant array<ulong2, 4>& four", "constant array<ulong2, 2>& four"
    )
    with pytest.raises(MetalArrayPrefixError):
        _translate(tmp_path, source, "directx")


# Two kernels pass arrays of one name, whose size is a constant at file scope, and two buffers each to a helper. A
# target that declares group memory outside the kernels declares one array for both.
NAMED_SIZE = HEADER + """
constant constexpr auto lanes = 32u;
inline void rotate(device float* o, threadgroup float* sums, float v, uint lane) {
    sums[lane] = v;
    o[lane] = sums[(lane + 1) % lanes];
}
kernel void first(device float* o [[buffer(0)]], device float* p [[buffer(1)]],
                  uint i [[thread_index_in_simdgroup]]) {
    threadgroup float sums[lanes];
    rotate(o, sums, 1, i);
    rotate(p, sums, 2, i);
}
kernel void second(device float* o [[buffer(0)]], device float* p [[buffer(1)]],
                   uint i [[thread_index_in_simdgroup]]) {
    threadgroup float sums[lanes];
    rotate(o, sums, 3, i);
    rotate(p, sums, 4, i);
}
"""


@pytest.mark.parametrize("size", ["32", "lanes"])
def test_a_helper_is_written_once_for_a_threadgroup_array(tmp_path, size):
    source = NAMED_SIZE.replace("sums[lanes];", f"sums[{size}];")
    code = _translate(tmp_path, source, "directx")
    declared = re.findall(r"groupshared float (\w+)\[(\w+)\];", code)
    assert declared == [("sums_1", size)]
    assert len(re.findall(r"void rotate\w*\([^;{]*\)\s*\{", code)) == 1


def test_arrays_of_two_sizes_stay_apart(tmp_path):
    source = NAMED_SIZE.replace("sums[lanes];", "sums[64];", 1)
    code = _translate(tmp_path, source, "directx")
    declared = re.findall(r"groupshared float (\w+)\[(\w+)\];", code)
    assert declared == [("first_sums", "64"), ("second_sums", "lanes")]
    assert len(re.findall(r"void rotate\w*\([^;{]*\)\s*\{", code)) == 2


# ``lib::min`` takes no part in a call of ``min`` in code that uses only the namespace ``metal``.
NAMESAKES = """#include <metal_stdlib>
namespace lib {
template <typename T> ::metal::enable_if_t<::metal::is_floating_point_v<T>, T> min(T a, T b) {
    return ::metal::min(b, a) + T(100);
}
template <typename T> struct pair { T a; };
template <typename T> T both(T a) { return min(a, T(2)); }
}
using namespace metal;
template <typename T> kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint m = min(i, 2u);
    float pair = o[m];
    o[i] = min(T(pair), T(5)) CALLS;
}
template [[host_name("run_f")]] kernel void run<float>(device float*, uint);
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("calls", ["", "+ lib::both(T(i)) * T(1000)"])
def test_a_call_means_the_library_where_the_namespace_of_a_namesake_is_not_used(
    tmp_path, target, calls
):
    source = NAMESAKES.replace("CALLS", calls)
    values = kernel_values(tmp_path, source, target, [("f", [3, 9])], 1)
    # min(3, 5), and with the second call min(0, 2) + 100 thousands.
    assert values[0][0] == (3 + 100_000 if calls else 3)


@pytest.mark.parametrize("target", ["metal", "directx", "opengl"])
def test_the_library_is_called_from_a_plain_kernel(tmp_path, target):
    source = """#include <metal_stdlib>
namespace lib {
template <typename T> ::metal::enable_if_t<::metal::is_floating_point_v<T>, T> min(T a, T b) {
    return ::metal::min(b, a);
}
}
using namespace metal;
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    uint m = min(i, 7u);
    o[m] = min(o[m], 1.0f);
}
"""
    code = _translate(tmp_path, source, target)
    assert re.search(r"= (?:metal::)?min\(\w+(?:\.\w)?, 7u\);", code), code


# The program's own overloads take pairs and ``long``; the calls with ``T`` mean the library's function.
OWN_OVERLOADS = HEADER + """
inline long simd_shuffle_and_fill_up(long data, long filling, ushort delta) {
    return as_type<long>(metal::simd_shuffle_and_fill_up(as_type<uint2>(data), as_type<uint2>(filling), delta));
}
template <typename T> struct Pair { T value; long index; };
template <typename T>
inline Pair<T> simd_shuffle_and_fill_up(Pair<T> data, Pair<T> filling, ushort delta) {
    Pair<T> r;
    r.value = simd_shuffle_and_fill_up(data.value, filling.value, delta);
    r.index = simd_shuffle_and_fill_up(data.index, filling.index, delta);
    return r;
}
template <typename T> struct Sum { static constexpr constant T init = T(3); };
template <typename Op, typename A> inline A before(Op op, A x) {
    return simd_shuffle_and_fill_up(x, Op::init, 1);
}
template <typename Op, typename T> inline Pair<T> before(Op op, Pair<T> x) {
    return simd_shuffle_and_fill_up(x, op.get_init(), 1);
}
template <typename T, typename Op>
kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    Op op;
    o[i] = before(op, o[i]) * T(10) + o[i];
}
template [[host_name("run_f")]] kernel void run<float, Sum<float>>(device float*, uint);
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_library_call_beside_overloads_for_the_program_s_own_structures(
    tmp_path, target
):
    values = kernel_values(tmp_path, OWN_OVERLOADS, target, [("f", [4])], 1)
    # The only lane gets the filling value.
    assert list(values[0]) == [34]


# ``MaxOp`` keeps the template ``peak`` in the program after the kernel's own call of it has become concrete.
SHARED_HELPER = """#include <metal_stdlib>
namespace lib { namespace metal {
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
inline T largest(T v) { return ::metal::max(v, T(1)); }
template <typename T, ::metal::enable_if_t<::metal::is_integral_v<T> && sizeof(T) != 8, bool> = true>
inline T largest(T v) { return ::metal::max(v, T(2)); }
template <typename T> T peak(device T* data, T val, uint i) {
    auto a = largest(val);
    data[i] = a;
    return largest(data[i]) + a;
}
template <typename T> T total(device T* data, T val, uint i) { data[i] = val; return data[i] + val; }
template <typename T> struct MaxOp {
    static T apply(device T* d, T v, uint i) { return lib::metal::peak(d, v, i); }
};
template <typename T> struct wide { using type = T; };
template <> struct wide<half> { using type = float; };
template <typename T> using wide_t = typename wide<T>::type;
} }
using namespace metal;
template <typename T> kernel void run(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    using W = lib::metal::wide_t<T>;
    W m = o[i];
    m = lib::metal::total(o, m, i);
    m = lib::metal::peak(o, m, i);
    o[i] = static_cast<T>(m);
}
template [[host_name("run_f")]] kernel void run<float>(device float*, uint);
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_helper_with_constrained_calls_is_written_once(tmp_path, target):
    code = _translate(tmp_path, SHARED_HELPER, "directx")
    assert len(re.findall(r"\bfloat peak_float\w*\([^;{]*\)\s*\{", code)) == 1, code
    values = kernel_values(tmp_path, SHARED_HELPER, target, [("f", [4])], 1)
    assert list(values[0]) == [16]


# The type of an outer call comes from the results of the calls inside it.
LIBRARY_RESULTS = HEADER + """
kernel void run(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float x = o[0];
    int digits = -int(o[1]);
    o[0] = rint(exp10(float(-digits)) * x) * exp10(float(digits));
    o[1] = max(powr(x, 2.0f) * 2, tanpi(0.25f) + 1);
    o[2] = abs(cospi(x * 0) - 3);
    o[3] = clamp(acospi(1.0f) + atan2pi(1.0f, 1.0f) + asinpi(0.0f) + atanpi(0.0f), 0.0f, 1.0f);
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_library_calls_type_the_calls_around_them(tmp_path, target):
    values = kernel_values(
        tmp_path, LIBRARY_RESULTS, target, [("f", [1.2345, 2, 0, 0])], 1
    )
    expected = [1.23, 2 * 1.2345**2, 2.0, 0.25]
    assert all(
        math.isclose(value, wanted, rel_tol=1e-4)
        for value, wanted in zip(values[0], expected)
    ), values
