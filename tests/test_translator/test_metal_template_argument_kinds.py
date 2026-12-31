"""Metal templates that share a name and differ in the kind of their first parameter, a number or a type.

``scaled<uchar>(v)`` can only mean ``template <typename T>``, and ``scaled<8, uchar>(v)`` and ``scaled<4>(v)`` only
``template <uint bits, typename T>``.
"""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
#include <metal_stdlib>
using namespace metal;
template <uint bits, typename T> float scaled(T value) {
    static_assert(bits <= sizeof(T) * 8, "too many bits");
    constexpr float step = 1.0f / ((1 << bits) - 1);
    return value * step;
}
template <typename T> float scaled(T value) { return scaled<sizeof(T) * 8, T>(value); }
template <uint bits, uint first, typename T> T field(T word) {
    const T mask = (1 << bits) - 1;
    return (word >> first) & mask;
}
template <uint bits, typename T> T stored(float value) {
    constexpr uint used = is_unsigned<T>::value ? bits : bits - 1;
    return static_cast<T>(round(((1 << used) - 1) * value));
}
template <typename T> T stored(float value) { return stored<sizeof(T) * 8, T>(value); }

kernel void run(device float* result [[buffer(0)]], const device uint* words [[buffer(1)]]) {
    result[0] = scaled<uchar>(uchar(words[0]));
    ushort word = ushort(words[1]);
    result[1] = scaled<4>(field<4, 8>(word));
    result[2] = scaled<4, ushort>(3);
    result[3] = float(stored<uchar>(0.6f));
    result[4] = float(stored<5, ushort>(1.0f));
    result[5] = float(stored<short>(1.0f));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_kind_of_an_argument_chooses_the_template(tmp_path, target):
    result, _words = kernel_values(
        tmp_path, KERNEL, target, [("f", [0.0] * 6), ("I", [51, 0x0F37])], 1
    )
    assert result == pytest.approx([0.2, 1.0, 0.2, 153.0, 31.0, 32767.0], rel=1e-6)


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_every_target_compiles_the_instances(tmp_path, target):
    assert compiled(tmp_path, KERNEL, target, ("compute",))
