"""``result_of<F, T>``: the result of calling a function object, as an alias template names it."""

import textwrap

import pytest

import crosstl
from crosstl.backend.Metal.instantiated_alias_types import InstantiatedAliasTypes
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

RESULT_OF = """\
#include <metal_stdlib>
using namespace metal;
template <typename F, typename... Args>
using result_of = decltype(::metal::declval<F>()(::metal::declval<Args>()...));
"""

FUNCTORS = """\
template <typename T> constexpr constant bool is_pair_v = is_same_v<T, float2> || is_same_v<T, half2>;
template <typename T> struct pair_of {};
template <> struct pair_of<float> { using type = float2; };
template <typename T> using pair_t = typename pair_of<T>::type;
template <typename T> struct Bounds { T low; T high; };
struct minifloat { uchar bits; };
typedef Bounds<long> Bounds_long;
struct less_op { template <typename T> bool operator()(const T a, const T b) { return a < b; } };
struct same_op { template <typename T> T operator()(const T a) { return a; } };
struct clamp_op { template <typename T> T operator()(const T a, const Bounds<T> b) { return clamp(a, b.low, b.high); } };
struct ratio_op {
    template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
    T operator()(const T a, const T b) { return a / b; }
    template <typename T, enable_if_t<is_integral_v<T>, bool> = true>
    float operator()(const T a, const T b) { return float(a) / float(b); }
};
struct norm_op {
    template <typename T, enable_if_t<is_pair_v<T>, bool> = true> float operator()(const T a) { return length(a); }
    template <typename T, enable_if_t<!is_pair_v<T>, bool> = true> T operator()(const T a) { return abs(a); }
};
struct polar_op {
    template <typename U> using ret_type = pair_t<U>;
    template <typename T> ret_type<T> operator()(const T r, const T t) { return ret_type<T>(r * cos(t), r * sin(t)); }
};
struct fixed_op {
    half operator()(half a) { return a; }
    float2 operator()(float a) { return float2(a); }
};
struct auto_op { template <typename T> auto operator()(const T a) { return a * 2; } };
struct twin_op {
    template <typename T> T operator()(const T a) { return a; }
    template <typename T> float operator()(T a) { return a; }
};
"""


@pytest.mark.parametrize(
    "reference, expected",
    [
        ("result_of<less_op, float, float>", "bool"),
        ("::result_of<same_op, half4>", "half4"),
        ("result_of<ratio_op, int, int>", "float"),
        ("result_of<ratio_op, half, half>", "half"),
        ("result_of<norm_op, float2>", "float"),
        ("result_of<norm_op, half>", "half"),
        ("result_of<polar_op, float, float>", "float2"),
        ("result_of<fixed_op, float>", "float2"),
        ("result_of<clamp_op, long, Bounds<long>>", "long"),
        ("result_of<clamp_op, long, Bounds_long>", "long"),
        ("result_of<same_op, minifloat>", "minifloat"),
        ("result_of<same_op, result_of<ratio_op, int, int>>", "float"),
        ("device result_of<less_op, int, int>* out", "device bool* out"),
        ("pair_t<float> z", "float2 z"),
    ],
)
def test_the_selected_call_operator_decides_the_type(reference, expected):
    aliases = InstantiatedAliasTypes(MetalPreprocessor(), RESULT_OF + FUNCTORS)

    assert aliases.expand(reference) == expected


@pytest.mark.parametrize(
    "reference",
    [
        "result_of<F, T>",  # still dependent
        "result_of<unknown_op, float>",
        "result_of<less_op, float>",  # no operator takes one argument
        "result_of<less_op, float, int>",  # T is deduced as two types
        "result_of<auto_op, float>",  # the body decides
        "result_of<twin_op, float>",  # ambiguous
        "result_of<polar_op, half, half>",  # pair_of<half> has no member
        "result_of<fixed_op, int>",  # both overloads need a conversion
    ],
)
def test_an_undecided_result_is_left_as_written(reference):
    aliases = InstantiatedAliasTypes(MetalPreprocessor(), RESULT_OF + FUNCTORS)

    assert aliases.expand(reference) == reference


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


KERNELS = """\
template <typename T, typename F>
kernel void apply(device result_of<F, T, T>* o [[buffer(0)]], constant T* a [[buffer(1)]],
                  uint i [[thread_position_in_grid]]) {
    F f;
    using res_t = result_of<F, T, T>;
    array<res_t, 2> tmp;
    tmp[0] = static_cast<res_t>(f(a[i], a[i + 1]));
    o[i] = tmp[0];
}
#define REGISTER(T, F, R) \\
    static_assert(is_same_v<R, ::result_of<F, T, T>>, "result"); \\
    template [[host_name("apply_" #F "_" #T)]] kernel void apply<T, F>( \\
        device ::result_of<F, T, T>* o [[buffer(0)]], constant T* a [[buffer(1)]], \\
        uint i [[thread_position_in_grid]]);
REGISTER(float, less_op, bool)
REGISTER(int, ratio_op, float)
REGISTER(half, ratio_op, half)
"""


def test_kernels_declare_buffers_with_the_result_type(tmp_path):
    output = _translate(tmp_path, RESULT_OF + FUNCTORS + KERNELS)

    assert "kernel void apply_less_op_float(device bool* o [[buffer(0)]]" in output
    assert "kernel void apply_ratio_op_int(device float* o [[buffer(0)]]" in output
    assert "kernel void apply_ratio_op_half(device half* o [[buffer(0)]]" in output
    assert "bool tmp[2];" in output
    assert "tmp[0] = float(ratio_op__operator_call__int(f, a[i], a[i + 1]));" in output


def test_a_typedef_that_takes_the_name_of_its_specialization_is_dropped(tmp_path):
    output = _translate(
        tmp_path,
        textwrap.dedent("""\
            #include <metal_stdlib>
            using namespace metal;
            template <typename T> struct Bounds { T low; T high; };
            typedef Bounds<int> Bounds_int;
            kernel void k(device int* o [[buffer(0)]], constant Bounds_int& b [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { o[i] = clamp(o[i], b.low, b.high); }
            """),
    )

    assert output.count("struct Bounds_int") == 1
    assert "constant Bounds_int& b [[buffer(1)]]" in output
