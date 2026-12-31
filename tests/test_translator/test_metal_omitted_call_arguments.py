"""Calls of Metal function templates that leave out arguments, and defaults that only a forward declaration states."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
struct Twice { float operator()(float x) const { return x * 2.0f; } };

template <typename T>
T by_type(T a, int n = 3) { return a * n; }
template <int N, typename T>
T by_value(T a, int n = N + 1, bool all = true) { return a * n * (all ? N : 1); }
template <typename T, int N = 2>
T by_both(T a, T b = T(N)) { return a * 10 + b; }
template <typename A, bool second = true>
float by_tag(const thread A& a, metal::bool_constant<second> = {}) { return second ? a.y : a.x; }
template <typename T, bool inverse = false, bool table = false>
T by_flags(T a, int offset = 3) { return inverse ? -a : a + T(offset); }
template <typename T, typename U = float>
T by_default(T a, U amount = U(0.5)) { return a + T(amount); }
template <typename T, typename P = Pair>
T by_structure(T a, P p = {}) { return a + p.a + 10 * p.b; }
template <typename T, typename Op = Twice>
T by_functor(T a, Op op = Op()) { return op(a); }
template <typename T, int N = 2>
void by_reference(thread T& a, T b = T(N), bool twice = false) { a += b; if (twice) a += b; }
template <typename T, int N = 2>
T from_buffer(const device T* p, uint at = N, uint2 more = uint2(0)) { return p[at] + more.x; }
template <typename T, int N = 2>
T by_overload(T a, T b, T c = T(N)) { return a * b * c; }
float by_overload(float a) { return a + 100.0; }
template <typename T>
T inside(T a) { return by_both(a) + by_both(a, T(3)) + by_both<T, 4>(a); }

namespace lib {
constant float base = 7.0;
template <typename T, int N = 2>
T scaled(T a, T b = base) { return a * N + b; }
}

template <typename T, int N = 2>
T declared(T a, int n = N + 1);
template <typename T>
T between(T a) { return declared(a) + declared(a, 1); }
template <typename U, int K>
U declared(U x, int n) { return x * n * K; }

template <typename T, int N = 3>
struct Sized;
template <typename T, int N>
struct Sized { T a; T get() const { return a * N; } };

kernel void calls(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    out[0] = by_type(v.y);
    out[1] = by_type(v.y, 5);
    out[2] = by_value<2>(v.y);
    out[3] = by_value<2>(v.y, 5);
    out[4] = by_value<2>(v.y, 5, false);
    out[5] = by_both(v.y);
    out[6] = by_both(v.y, 5.0f);
    out[7] = by_both<float, 4>(v.y);
    out[8] = by_tag(v) + 10 * by_tag(v, metal::false_type{}) + 100 * by_tag<float2, false>(v);
    out[9] = by_structure(v.y) + by_structure(v.y, Pair{3.0, 4.0});
    out[10] = by_functor(v.y) + by_functor(v.y, Twice{});
    float w = 1.0;
    by_reference(w);
    by_reference(w, 4.0f);
    by_reference(w, 4.0f, true);
    out[11] = w;
    out[12] = from_buffer(in) + 10 * from_buffer(in, 1u) + 100 * from_buffer(in, 1u, uint2(3));
    out[13] = by_overload(v.y) + by_overload(v.y, v.y) + by_overload(v.y, v.y, v.y);
    out[14] = inside(v.y);
    out[15] = lib::scaled(v.y) + lib::scaled(v.y, 1.0f);
    out[16] = between(v.y) + declared<float, 3>(v.y);
    Sized<float> sized{v.y};
    out[17] = sized.get();
    out[18] = by_default<float>(v.y);
    out[19] = by_flags<float>(v.y) + by_flags<float, true>(v.x);
}
"""
EXPECTED = [
    *(6, 10, 12, 20, 10),
    *(22, 25, 24),
    2 + 10 + 100,
    2 + 2 + 3 + 40,
    8,
    1 + 2 + 4 + 8,
    3 + 20 + 500,
    102 + 8 + 8,
    22 + 23 + 24,
    11 + 5,
    12 + 4 + 24,
    6,
    2.5,
    4,
]


@pytest.mark.parametrize("target", TARGETS)
def test_a_call_may_leave_out_arguments_with_defaults(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("f", [1.0, 2.0, 3.0, 4.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]


def test_a_template_keeps_its_text_when_no_call_deduces_an_omitted_argument():
    declared = (
        "template <typename T, int N = 2>\nT f(T a, int n = N + 1) { return a * n; }"
    )
    source = f"""#include <metal_stdlib>
using namespace metal;
{declared}
kernel void k(device float* out [[buffer(0)]]) {{ out[0] = f(out[1], 4) + f<float, 3>(out[2]); }}
"""
    preprocessor = MetalPreprocessor()
    assert declared in preprocessor.lower_template_spellings(source)
    shorter = preprocessor.lower_template_spellings(source.replace(", 4)", ")"))
    assert "T f(T a, int n) {" in shorter
    assert "T f(T a) { return f<T, N>(a, N + 1); }" in shorter


def test_explicit_type_and_defaulted_flags_keep_one_function():
    declared = """template <typename T, bool inverse = false, bool table = false>
T adjust(T value, const device T* weights = nullptr) { return inverse ? -value : value; }"""
    source = declared + "\nfloat run(float x) { return adjust<float>(x); }\n"
    lowered = MetalPreprocessor().lower_template_spellings(source)
    assert declared in lowered
    assert lowered.count("T adjust(") == 1


def test_a_defaulted_type_still_deduced_from_a_supplied_argument_gets_an_overload():
    declared = """template <typename T, typename U = int>
T mix_two(T a, U b, T bias = T(3)) { return a + T(b) + bias; }"""
    source = declared + "\nfloat run(float x) { return mix_two<float>(x, 1.5f); }\n"
    lowered = MetalPreprocessor().lower_template_spellings(source)
    assert "T mix_two(T a, U b) { return mix_two<T, U>(a, b, T(3)); }" in lowered
