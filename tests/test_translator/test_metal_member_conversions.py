"""Metal member functions with several overloads, called with arguments that need a conversion."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
struct Mix {
    float k;
    float at(float x) const { return x + k; }
    // A number converts to `float3` as well as to `float`, so these take only arguments of their own types.
    float pick(float x) const { return x + k; }
    float3 pick(float3 x) const { return x * 10; }
    Pair at(Pair p) const { return Pair{p.b, p.a}; }
    int kind(int x) const { return 1; }
    int kind(float x) const { return 2; }
    int kind(float2 x) const { return 3; }
    int two(int x, float y) const { return 1; }
    int two(float x, float2 y) const { return 2; }
    int two(uint x, uint y) const { return 3; }
    static int make(int x) { return 1; }
    static int make(uint x) { return 2; }
    int bind(const thread float& x) const { return 1; }
    int bind(thread int& x) const { return 2; }
    float operator()(float x) const { return x; }
    Pair operator()(Pair p) const { return p; }
    float all(int x) const { return at(x) + this->at(2) + (*this)(x); }
};
Mix mix_of(float k) { return Mix{k}; }
template <typename T> T twice(T a) { return a * 2; }

kernel void conversions(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    Mix m{0.5};
    Pair p{1, 2};
    int i = int(v.y);
    short s = 3;
    uchar u = 2;
    bool b = true;
    out[0] = m.at(1); out[1] = m.at(i); out[2] = m.at(p).a; out[3] = m.at(v.x); out[4] = m.at(s);
    out[5] = m.kind(s); out[6] = m.kind(b); out[7] = m.kind(v.x); out[8] = m.kind(v); out[9] = m.kind(u);
    out[10] = m.two(s, 2.0); out[11] = m.two(v.x, v); out[12] = m.two(s, v); out[13] = m.two(4u, 2u);
    out[14] = m.two(4, 2);
    out[15] = Mix::make(s); out[16] = Mix::make(u); out[17] = Mix::make(2u);
    out[18] = m.bind(i); out[19] = m.bind(v.x);
    out[20] = m.kind(short(1));
    out[21] = m(i); out[22] = m(p).b;
    out[23] = twice(m.at(1)); out[24] = twice(m.at(1) + m.kind(s));
    out[25] = m.all(4);
    out[26] = mix_of(v.x).at(i); out[27] = mix_of(v.x).pick(float3(1)).y; out[28] = mix_of(1).kind(s);
    out[29] = m.pick(v.y);
}
"""
EXPECTED = [
    *(1.5, 2.5, 2, 1.5, 3.5),
    *(1, 1, 2, 3, 1),
    *(1, 2, 2, 3),
    1,
    *(1, 1, 2),
    *(2, 1, 1),
    *(2, 2),
    *(3, 5),
    4.5 + 2.5 + 4,
    *(3, 10, 1),
    2.5,
]


@pytest.mark.parametrize("target", TARGETS)
def test_the_best_conversion_decides_the_member_overload(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]


def test_a_member_call_without_a_best_overload_is_refused(tmp_path):
    # ``short`` to ``half`` and to ``float`` are both conversions ([over.ics.rank]).
    path = tmp_path / "ambiguous.metal"
    path.write_text("""
#include <metal_stdlib>
using namespace metal;
struct Mix {
    float at(float x) const { return x; }
    float at(half x) const { return x; }
};
kernel void ambiguous(device float* out [[buffer(0)]], const device short* in [[buffer(1)]]) {
    Mix m;
    out[0] = m.at(in[0]);
}
""")
    with pytest.raises(ValueError, match="at"):
        crosstl.translate(str(path), backend="directx", format_output=False)
