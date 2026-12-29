"""A Metal type trait that derives from ``metal::true_type`` or ``metal::integral_constant`` has its ``value``."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#include <metal_stdlib>
using namespace metal;
template <typename T> struct is_wide : metal::false_type {};
template <> struct is_wide<float> : public true_type {};
template <typename T> struct lanes : metal::integral_constant<int, 1> {};
template <typename T, int N> struct lanes<vec<T, N>> : metal::integral_constant<int, N> {};
template <typename T> struct is_small : metal::bool_constant<(sizeof(T) < 4)> {};
struct Yes : metal::true_type {};
struct Also : Yes {};
struct Own : metal::true_type { static constexpr constant bool value = false; };
template <typename T> int describe(T x) {
    return (is_wide<T>::value ? 100 : 200) + lanes<T>::value * 10 + (is_small<T>::value ? 1 : 0);
}
kernel void k(device int* o [[buffer(0)]]) {
    o[0] = describe(1.0f);
    o[1] = describe(short(1));
    o[2] = describe(float3(1.0f));
    o[3] = Yes::value ? 1 : 0;
    o[4] = Also::value ? 1 : 0;
    o[5] = Own::value ? 1 : 0;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_trait_has_the_value_of_its_base(tmp_path, target):
    written = kernel_values(tmp_path, SOURCE, target, [("i", [9] * 6)], 1)[0]
    assert written == [110, 211, 230, 1, 1, 0]


def test_a_program_may_declare_its_own_true_type(tmp_path):
    source = """#include <metal_stdlib>
struct true_type { static constexpr constant int value = 7; };
struct Mine : metal::true_type {};
kernel void k(device int* o [[buffer(0)]]) { o[0] = Mine::value + true_type::value; }
"""
    assert kernel_values(tmp_path, source, "vulkan", [("i", [0])], 1)[0] == [8]
