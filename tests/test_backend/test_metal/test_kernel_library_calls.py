"""Calls and templates of large Metal kernel libraries.

PyTorch's Metal kernels keep their helpers in ``namespace c10::metal``: ``min`` and ``max`` beside the library's,
functors whose overloads a variable template selects, loads that spell their result type and unused reductions. The
importer could not type or select several of these and refused the kernels.
"""

import textwrap

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


FUNCTOR = """\
struct Square {
    template <typename T> T operator()(const T x) { return x * x; }
};
"""


@pytest.mark.parametrize(
    "declaration", ["array<float, 4> tile;", "metal::array<float, (2 + 2)> tile;"]
)
def test_elements_of_a_library_array_are_typed(tmp_path, declaration):
    output = _translate(
        tmp_path,
        FUNCTOR + f"""\
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    Square f;
    {declaration}
    for (uint j = 0; j < 4; ++j) {{ tile[j] = o[j]; }}
    o[i] = f(tile[i & 3]);
}}
""",
    )

    assert "Square__operator_call__float(f, tile[i & 3])" in output


LOADS = """\
template <typename T> T load(constant void* p, long offset) {
    return *reinterpret_cast<constant T*>(static_cast<constant char*>(p) + offset);
}
template <typename T> T load(device const void* p, long offset) {
    return *reinterpret_cast<device const T*>(static_cast<device const char*>(p) + offset);
}
"""


def test_a_call_that_spells_its_result_type_is_typed(tmp_path):
    output = _translate(
        tmp_path,
        LOADS + FUNCTOR + """\
kernel void k(device const float* p [[buffer(0)]], device float* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Square f;
    o[i] = f(load<float>(p, long(i) * 4));
}
""",
        "cgl",
    )

    assert "Square__operator_call__float(f, load" in output


CONSTRAINED = """\
namespace lib { namespace metal {
template <typename T>
constexpr constant bool is_complex_v = ::metal::is_same_v<T, float2> || ::metal::is_same_v<T, half2>;
}}
using namespace lib::metal;
struct Combine {
    template <typename T, enable_if_t<!is_complex_v<T>, bool> = true>
    T operator()(const T a, const T b) { return a * b; }
    template <typename T, enable_if_t<is_complex_v<T>, bool> = true>
    T operator()(const T a, const T b) { return a - b; }
};
"""


@pytest.mark.parametrize("element, operator", [("float", "*"), ("float2", "-")])
def test_a_variable_template_selects_the_functor_overload(tmp_path, element, operator):
    output = _translate(
        tmp_path,
        CONSTRAINED + f"""\
kernel void k(device {element}* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    Combine f;
    {element} a = o[0];
    o[i] = f(a, a);
}}
""",
    )

    assert f"return a {operator} b;" in output
    assert f"Combine__operator_call__{element}(f, a, a)" in output


EXTREMA = """\
namespace lib { namespace metal {
template <typename T>
::metal::enable_if_t<::metal::is_floating_point_v<T>, T> max(T a, T b) {
    return ::metal::isunordered(a, b) ? NAN : ::metal::max(b, a);
}
template <typename T, typename U>
::metal::enable_if_t<::metal::is_integral_v<T> && ::metal::is_integral_v<U>, T> max(T a, U b) {
    return ::metal::max(a, static_cast<T>(b));
}
template <typename T>
::metal::enable_if_t<::metal::is_floating_point_v<T>, T> min(T a, T b) {
    return ::metal::isunordered(a, b) ? NAN : ::metal::min(b, a);
}
template <>
inline bfloat max(bfloat a, bfloat b) { return bfloat(::metal::max(float(b), float(a))); }
}}
"""


def test_nested_calls_of_overloads_that_return_their_first_argument(tmp_path):
    output = _translate(
        tmp_path,
        EXTREMA + """\
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = lib::metal::min(lib::metal::max(o[i] + 3.0f, .0f), 6.f);
}
""",
    )

    assert "o[i] = min_float(max_float(o[i] + 3.0, 0.0), 6.0);" in output


def test_a_specialization_goes_with_its_primary(tmp_path):
    # The library's max wins this call. `template <> bfloat max` is no overload of its own that could compete.
    output = _translate(
        tmp_path,
        EXTREMA + """\
using namespace lib::metal;
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = max(o[i] + 3.0f, .0f);
}
""",
    )

    assert "o[i] = max(o[i] + 3.0, 0.0);" in output
    assert "bfloat" not in output


def test_unused_templates_behind_an_unused_struct_template_are_dropped(tmp_path):
    output = _translate(
        tmp_path,
        """\
namespace lib { namespace metal {
template <typename T, ::metal::enable_if_t<::metal::is_floating_point_v<T>, bool> = true>
T simd_max(T v) { return ::metal::simd_any(::metal::isnan(v)) ? ::metal::numeric_limits<T>::quiet_NaN() : v; }
template <typename T, ::metal::enable_if_t<::metal::is_integral_v<T>, bool> = true>
T simd_max(T v) { return ::metal::simd_max(v); }
template <typename T> struct MaxReduction {
    static T reduce(T v) { return lib::metal::simd_max(v); }
};
}}
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = ::metal::simd_max(o[i]);
}
""",
    )

    assert "o[i] = simd_max(o[i]);" in output
    assert "quiet_NaN" not in output


def test_globally_qualified_library_names(tmp_path):
    output = _translate(
        tmp_path,
        """\
kernel void k(device int2* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const auto fill = as_type<int2>(::metal::numeric_limits<long>::max());
    o[i] = ::metal::simd_shuffle_and_fill_down(o[i], fill, ushort(1));
}
""",
    )

    assert "9223372036854775807" in output
    assert "simd_shuffle_and_fill_down(o[i], fill, " in output


def test_a_vector_arm_types_a_conditional_argument(tmp_path):
    output = _translate(
        tmp_path,
        """\
template <typename T, typename U, enable_if_t<is_same_v<U, T>, bool> = true>
T cast_to(const U v) { return v; }
template <typename T, typename U, enable_if_t<!is_same_v<U, T>, bool> = true>
T cast_to(const U v) { return T(v); }
kernel void k(device float2* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    o[i] = cast_to<float2>(i > 2 ? o[i] * 2.0f : 0);
}
""",
    )

    assert "cast_to_float2_float2(" in output


OFFSET = """\
constant constexpr unsigned rank = 4;
template <typename T>
T offset_from(thread T position[rank], constant long* strides, uint count) {
    T sum = 0;
    for (uint i = 0; i < count; ++i) { sum += position[i] * T(strides[i]); }
    return sum;
}
kernel void k(device float* o [[buffer(0)]], constant long* s [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    PLACE
    position[0] = int(i);
    o[offset_from(position, s, 1)] = 1.0f;
}
"""


@pytest.mark.parametrize("place", ["int position[rank];", "int position[4];"])
def test_an_array_parameter_deduces_its_element_type(tmp_path, place):
    output = _translate(tmp_path, OFFSET.replace("PLACE", place))

    assert "o[offset_from_int(position, s, 1)] = 1.0;" in output
