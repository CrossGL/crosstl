"""Helpers of large Metal kernel libraries: trait structures, packed atomics, vectors sized by a parameter.

PyTorch's UpSample and Embedding kernels add into 16-bit elements through a compare-and-swap loop over 32-bit atomics,
pick atomic and result types with specialized trait structures, and copy ``array<long, N>`` strides into vectors. The
importer refused these kernels or lost the template a remaining call named.
"""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


TRAITS = """\
namespace lib { namespace metal {
template <typename T> struct Atomic {};
template <typename T> using Atomic_t = typename Atomic<T>::type;
template <typename T>
static inline void add_packed(device ::metal::atomic<uint>* data, long offset, T value) {
    auto address = reinterpret_cast<ulong>(data);
    auto misaligned = (address % alignof(::metal::atomic<uint>)) / sizeof(T);
    data = reinterpret_cast<device ::metal::atomic<uint>*>(
        reinterpret_cast<device char*>(data) - misaligned * sizeof(T));
    offset += misaligned;
    constexpr auto lanes = sizeof(uint) / sizeof(T);
    auto word = data + (offset / lanes);
    auto old = ::metal::atomic_load_explicit(word, ::metal::memory_order_relaxed);
    union { uint bits; T lane[lanes]; } value_of;
    do {
        value_of.bits = old;
        value_of.lane[offset & (lanes - 1)] += value;
    } while (!::metal::atomic_compare_exchange_weak_explicit(
        word, &old, value_of.bits, ::metal::memory_order_relaxed, ::metal::memory_order_relaxed));
}
template <> struct Atomic<float> {
    using type = ::metal::atomic<float>;
    static inline void add(device type* data, long offset, float value) {
        ::metal::atomic_fetch_add_explicit(data + offset, value, ::metal::memory_order_relaxed);
    }
};
template <> struct Atomic<half> {
    using type = ::metal::atomic<uint>;
    static inline void add(device type* data, long offset, half value) { add_packed(data, offset, value); }
};
}}
using namespace lib::metal;
"""


def test_a_trait_structure_selects_the_atomic_type(tmp_path):
    output = _translate(
        tmp_path,
        TRAITS + """\
template <typename T>
void bump(device Atomic_t<T>* data, long offset, float value) {
    Atomic<T>::add(data, offset, static_cast<T>(value));
}
kernel void k(device Atomic_t<float>* a [[buffer(0)]], device Atomic_t<half>* b [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    bump<float>(a, long(i), 1.0f);
    bump<half>(b, long(i), 2.0f);
}
""",
    )

    assert "kernel void k(device float* a [[buffer(0)]], device uint* b" in output
    assert "half lane[2];" in output
    assert "address % 4 / 2" in output
    assert "add_packed_half(data, offset, value);" in output


def test_overloads_told_apart_by_argument_count(tmp_path):
    output = _translate(
        tmp_path,
        TRAITS + """\
template <typename T, uint N>
void bump(device Atomic_t<T>* data, vec<long, N> strides, vec<long, N> at, float value) {
    long offset = 0;
    for (uint i = 0; i < N; i++) { offset += at[i] * strides[i]; }
    Atomic<T>::add(data, offset, static_cast<T>(value));
}
template <typename T>
void bump(device Atomic_t<T>* data, uint offset, float value) {
    Atomic<T>::add(data, offset, static_cast<T>(value));
}
kernel void k(device Atomic_t<float>* a [[buffer(0)]], constant long4& strides [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    long4 s = strides;
    for (int d = 0; d < 4; d++) {
        bump<float>(a, i, (d & 1) + float((d & 2) >> 1));
        bump<float>(a, s, long4(i, d, 0, 1), 1.0f);
    }
}
""",
    )

    assert "bump_float(a, i, (d & 1) + float((d & 2) >> 1));" in output
    assert "bump_float_4(a, s, long4(i, d, 0, 1), 1.0);" in output


ALIASED_ARRAY = """\
namespace lib { namespace metal {
template <typename T, unsigned N> using array = ::metal::array<T, N>;
}}
struct Params { ::lib::metal::array<int64_t, 4> strides; };
template <typename T, size_t N>
inline vec<T, N> to_vec(constant ::lib::metal::array<T, N>& a) {
    vec<T, N> v;
    for (size_t i = 0; i < N; i++) { v[i] = a[i]; }
    return v;
}
kernel void k(device float* o [[buffer(0)]], device const float* g [[buffer(1)]],
              constant Params& p [[buffer(2)]], uint3 id [[thread_position_in_grid]]) {
    const auto s = CONVERSION;
    for (auto plane = id.z; plane < 4; plane += 2) {
        const auto n = plane / 2;
        device const auto* row = g + n * s.x + id.y * s.y;
        o[id.x] = row[id.x];
    }
}
"""


@pytest.mark.parametrize(
    "conversion, declared",
    [
        ("to_vec(p.strides)", "long4 s = to_vec_int64_t_4(p.strides);"),
        ("vec<int, 4>(to_vec(p.strides))", "int4 s = int4(to_vec_int64_t_4("),
    ],
)
def test_strides_copied_into_a_vector(tmp_path, conversion, declared):
    output = _translate(tmp_path, ALIASED_ARRAY.replace("CONVERSION", conversion))

    assert declared in output
    assert "const device float* row = g + n * s.x + id.y * s.y;" in output


def test_a_trait_result_type_of_nested_calls(tmp_path):
    output = _translate(
        tmp_path,
        """\
template <typename T> struct result { typedef float type; };
template <> struct result<int> { typedef int type; };
template <typename T> using result_t = typename result<T>::type;
template <typename T> result_t<T> mix_of(T a, T b, float x) { return a * (1 - x) + b * x; }
kernel void k(device const half* a [[buffer(0)]], device const int* n [[buffer(1)]],
              device float* o [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    auto p = mix_of(a[i], a[i + 1], 0.5f);
    auto q = mix_of(p, p, 0.5f);
    auto r = mix_of(n[i], n[i + 1], 0.5f);
    o[i] = q + mix_of(r, r, 0.5f);
}
""",
    )

    assert "float mix_of_half(half a, half b, float x)" in output
    assert "float q = mix_of_float(p, p, 0.5);" in output
    assert "int r = mix_of_int(" in output
    assert "mix_of_int(r, r, 0.5)" in output


def test_default_template_arguments_name_their_own_structure(tmp_path):
    output = _translate(
        tmp_path,
        """\
template <typename I = uint32_t> struct Params { I stride; long pad; };
template <typename O>
static inline void resolve(uint t, constant Params<uint32_t>& p, thread O& g) { g = O(p.stride) * t; }
template <typename O>
kernel void count(device uint* o [[buffer(0)]], constant Params<uint32_t>& p [[buffer(1)]],
                  uint t [[thread_position_in_grid]]) {
    O g = 0;
    resolve(t, p, g);
    o[t] = uint(g);
}
template [[host_name("count_uint")]] kernel void count<uint>(
    device uint* o [[buffer(0)]], constant Params<uint32_t>& p [[buffer(1)]], uint t [[thread_position_in_grid]]);
""",
    )

    assert output.count("struct Params") == 1
    assert "constant Params_uint32_t& p" in output


@pytest.mark.parametrize(
    "expression, value",
    [
        ("alignof(float3)", "16"),
        ("alignof(packed_float3)", "4"),
        ("alignof(atomic<uint>)", "4"),
        ("sizeof(::metal::atomic<ulong>)", "8"),
        ("alignof(Pair)", "8"),
    ],
)
def test_alignof_and_atomic_layouts(tmp_path, expression, value):
    output = _translate(
        tmp_path,
        f"""\
struct Pair {{ float2 a; float b; }};
kernel void k(device uint* o [[buffer(0)]]) {{ o[0] = {expression}; }}
""",
    )

    assert f"o[0] = {value};" in output


def test_an_unused_template_with_a_dependent_union_is_dropped(tmp_path):
    output = _translate(
        tmp_path,
        TRAITS + """\
kernel void k(device uint* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = i; }
""",
    )

    assert "union" not in output


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("n & 1", "int"),
        ("u >> n", "uint"),
        ("s & s", "int"),
        ("v & 1", "uint2"),
        ("1 << u", "int"),
        ("f + (n & 1)", "float"),
        ("n + 1 & 3", "int"),
        ("~s", "int"),
        ("!n", "bool"),
        ("n < 2", "bool"),
        ("v == v", "bool2"),
        ("n > 0 && f > 1.0f", "bool"),
        ("n ? f : 1", "float"),
        # Refused: no built-in operator, or two vector widths.
        ("f & 1", None),
        ("v & w", None),
        ("n & unknown", None),
    ],
)
def test_types_of_bitwise_and_logical_arguments(expression, expected):
    types = {
        "n": "int",
        "u": "uint",
        "s": "ushort",
        "f": "float",
        "v": "uint2",
        "w": "uint3",
    }

    assert MetalPreprocessor()._infer_argument_type(expression, {}, types) == expected
