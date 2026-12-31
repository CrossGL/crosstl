"""Values that a Metal call hands over as a type, such as ``metal::true_type{}``."""

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalStructMethodError
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <int n> using Int = metal::integral_constant<int, n>;
struct Pick {
    template <typename A, bool second = false>
    static float flag(const thread A& a, metal::bool_constant<second>) { return second ? a.y : a.x; }
    template <typename A, int at = 0>
    static float place(const thread A& a, metal::integral_constant<int, at>) { return a[at]; }
};
struct Late {
    template <typename A, int at = 0>
    static float place(const thread A& a, metal::integral_constant<int, at>) { return a[at]; }
};
template <typename A, bool second = false>
float flag(const thread A& a, metal::bool_constant<second>) { return second ? a.y : a.x; }
template <typename A, int at = 0>
float place(const thread A& a, Int<at>) { return a[at]; }
template <typename A, int at = 0>
float both(const thread A& a, Int<at> t) { return place(a, t) + Late::place(a, t); }
template <typename A, typename Tag>
float any(const thread A& a, Tag t) { return place(a, t); }
template <typename T, typename A>
float by_type(const thread A& a) { return flag(a, metal::bool_constant<metal::is_same_v<T, float>>{}); }
template <typename T, typename A>
float by_trait(const thread A& a) { return flag(a, metal::is_same<T, float>{}) + flag(a, metal::is_integral<T>()); }
template <typename A, uint base = 0, bool last = true>
float mixed(const thread A& a, uint k, metal::bool_constant<last>) { return last ? a[base + k] : -1.0f; }

kernel void choose(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
STATEMENTS
}
"""
# Each picks the second number, 2, unless it says otherwise. The default of the parameter would pick the first.
CALLS = {
    "Pick::flag(v, metal::true_type{})": 2,
    "Pick::flag(v, metal::false_type{})": 1,
    "Pick::flag(v, metal::bool_constant<true>{})": 2,
    "Pick::flag(v, metal::integral_constant<bool, true>{})": 2,
    "Pick::place(v, metal::integral_constant<int, 1>{})": 2,
    "Pick::place(v, Int<1>{})": 2,
    "flag(v, metal::true_type{})": 2,
    "flag(v, true_type())": 2,
    "flag(v, metal::bool_constant<(2 > 1)>{})": 2,
    "flag(v, metal::conditional_t<(2 > 1), metal::true_type, metal::false_type>{})": 2,
    "place(v, Int<1>{})": 2,
    "place<float2, 1>(v, Int<1>{})": 2,
    "any(v, Int<1>{})": 2,
    "both(v, Int<1>{})": 4,
    "by_type<float>(v)": 2,
    "by_type<half>(v)": 1,
    "by_trait<float>(v)": 3,
    "by_trait<int>(v)": 3,
    "by_trait<half>(v)": 2,
    "mixed(v, 1u, metal::true_type{})": 2,
    "mixed(v, 1u, metal::false_type{})": -1,
}
LOCALS = {
    "metal::true_type yes; out[{0}] = flag(v, yes);": 2,
    "metal::true_type yes; out[{0}] = Pick::flag(v, yes);": 2,
    "const metal::integral_constant<int, 1> one{{}}; out[{0}] = place(v, one);": 2,
    "constexpr auto one = Int<1>{{}}; out[{0}] = place(v, one);": 2,
    "using yes = metal::true_type; out[{0}] = flag(v, yes{{}});": 2,
}


@pytest.mark.parametrize("target", TARGETS)
def test_the_argument_decides_and_not_the_default(tmp_path, target):
    lines = [f"out[{i}] = {call};" for i, call in enumerate(CALLS)]
    lines += [f"{{ {local.format(len(CALLS) + i)} }}" for i, local in enumerate(LOCALS)]
    expected = [float(value) for value in (*CALLS.values(), *LOCALS.values())]
    out, _ = kernel_values(
        tmp_path,
        SOURCE.replace("STATEMENTS", "\n".join(f"    {line}" for line in lines)),
        target,
        [("f", [0.0] * len(expected)), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == expected


OPERANDS = """
#include <metal_stdlib>
using namespace metal;
template <int n> using Int = metal::integral_constant<int, n>;
struct Rows {
    template <typename StepX, typename StepY>
    static void load(thread float4& to, const device float* from, StepX step_x, StepY step_y) {
        for (short i = 0; i < 2; ++i)
            for (short j = 0; j < 2; ++j) to[i * 2 + j] = from[i * step_x + j * step_y];
    }
};
template <typename A, typename B, typename Flag>
int mix_up(A a, B b, Flag flag) {
    int found = a + 10 * b;
    if (flag) found += 100;
    if (!flag) found += 200;
    return flag && a < b ? -found : found + b() + Flag::value;
}
kernel void strides(device float4* out [[buffer(0)]], const device float* in [[buffer(1)]],
                    device int* numbers [[buffer(2)]], constant int& wide [[buffer(3)]]) {
    float4 v;
    Rows::load(v, in, wide, Int<1>{});
    out[0] = v;
    Rows::load(v, in, metal::integral_constant<int, 2>{}, Int<3>{});
    out[1] = v;
    numbers[0] = mix_up(wide, Int<3>{}, metal::false_type{});
    numbers[1] = mix_up(Int<2>{}, Int<3>{}, metal::true_type{});
    numbers[2] = mix_up(Int<4>{}, metal::integral_constant<short, -3>{}, metal::true_type{});
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_constants_of_the_library_are_operands(tmp_path, target):
    out, _, numbers, _ = kernel_values(
        tmp_path,
        OPERANDS,
        target,
        [
            ("f", [0.0] * 8),
            ("f", [float(i) for i in range(16)]),
            ("i", [0] * 3),
            ("i", [5]),
        ],
        groups=1,
    )
    assert list(out) == [0.0, 1.0, 5.0, 6.0, 0.0, 3.0, 2.0, 5.0]
    # 5 + 30 + 200 + 3, -(2 + 30 + 100), 4 - 30 + 100 - 3 + 1
    assert list(numbers) == [238, -132, 72]


def test_an_argument_without_a_constant_is_refused(tmp_path):
    path = tmp_path / "undecided.metal"
    path.write_text(SOURCE.replace("STATEMENTS", "out[0] = Pick::place(v, 1);"))
    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        crosstl.translate(str(path), "vulkan", format_output=False)
