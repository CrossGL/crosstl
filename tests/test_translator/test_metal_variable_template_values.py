"""Metal variable templates of any type, with specializations, and traits whose partial specialization has more parameters."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
template <typename T> struct Rank { static constexpr constant int value = 1; };
template <typename T, int N> struct Rank<vec<T, N>> { static constexpr constant int value = N; };

template <typename T> constexpr constant T two = T(2);
template <typename T> constexpr constant T start = T(2.5);
template <> constexpr constant int start<int> = 7;
template <typename T> constexpr constant T start<vec<T, 2>> = T(30);
template <typename T, int N = 4> inline constexpr constant int bytes = sizeof(T) * N;
template <int N> constexpr constant int factorial = N * factorial<N - 1>;
template <> constexpr constant int factorial<0> = 1;
template <typename T> constexpr constant vec<T, 3> ones = vec<T, 3>(1);
template <typename T> constexpr constant T largest = numeric_limits<T>::max();
template <typename T> constexpr constant int rank = Rank<T>::value;

template <typename T> T twice(T x) { return x * two<T> + T(rank<T>); }
template <typename T> float branch(T x) {
    if constexpr (rank<T> > 1) {
        return x.y;
    } else {
        return x;
    }
}
template <typename T> struct Sums {
    T values[rank<T> + 1];
    T first() const { return values[0] * two<T>; }
};

kernel void values(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    Sums<float> sums = {{v.x, v.y}};
    BODY
}
"""
CASES = {
    "values": [
        ("two<float> * v.y", 4),
        ("bytes<float2, 3> + bytes<float>", 40),
        ("factorial<4>", 24),
        ("ones<float>.y + ones<int>.z", 2),
        ("largest<int> == 2147483647", 1),
    ],
    "specializations": [
        ("start<float>", 2.5),
        ("start<int>", 7),
        ("start<float2>", 30),
        ("Rank<float3>::value * 10 + Rank<int>::value", 31),
    ],
    "templates": [
        ("twice(v.y)", 5),
        ("twice(v).y", 6),
        ("branch(v.x)", 1),
        ("branch(v)", 2),
        ("rank<float4>", 4),
        ("sums.first() + sums.values[1]", 4),
    ],
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_variable_templates_have_their_values(tmp_path, target, case):
    lines = [f"out[{i}] = {text};" for i, (text, _) in enumerate(CASES[case])]
    source = SOURCE.replace("BODY", "\n    ".join(lines))
    buffers = [("f", [0.0] * 8), ("f", [1.0, 2.0])]
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[: len(lines)] == [value for _, value in CASES[case]]


@pytest.mark.parametrize("target", ("cgl", "metal"))
def test_instances_name_no_variable_template(tmp_path, target):
    path = tmp_path / "values.metal"
    path.write_text(SOURCE.replace("BODY", "out[0] = twice(v.x) + branch(v);"))
    code = crosstl.translate(str(path), target, format_output=False)
    assert "u3c" not in code
    assert "twice<" not in code and "rank<" not in code
