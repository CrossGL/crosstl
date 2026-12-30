"""Metal template calls whose arguments are results of function objects and member functions."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Negate { float operator()(float x) const { return -x; } };
struct Scale {
    using value_type = float;
    float k;
    template <typename U> U operator()(U x) const { return -x; }
    value_type get() const { return k; }
    float get(float d) const { return k + d; }
    int count() const { return 3; }
    Scale more() const { return Scale{k + 1}; }
};
struct Complex {
    float re; float im;
    Complex times(Complex o) const { return {re * o.re - im * o.im, re * o.im + im * o.re}; }
};
struct Conjugate { Complex operator()(Complex x) const { return {x.re, -x.im}; } };

template <typename T, typename Op>
T apply(T a, Op op) { return op(a); }
template <typename T, typename Op>
T repeat(T a, Op op, int n) { return op(a) * n; }
template <typename T, typename Op>
T by_result(T a, Op op) { return repeat(op(a), op, 2) + repeat(op(a) + 1, op, 1); }
template <typename T, typename Op>
T by_reference(T a, const thread Op& op) { return repeat(op(a), op, 2); }
template <typename T, typename Op>
T by_member(T a, Op op) { return repeat(op.get(), Negate{}, 2) + repeat(op.get(a), op, op.count()); }
template <typename T, typename Op>
T rotated(T a, Op op) { return apply(op(a), op).times(a); }

kernel void objects(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    Negate negate;
    Scale scale{3.0};
    out[0] = by_result(v.y, negate);
    out[1] = by_reference(v.y, negate);
    out[2] = by_result(v.y, Scale{1.0});
    out[3] = by_member(v.y, Scale{v.x});
    out[4] = repeat(scale.get(), negate, 2) + repeat(scale(v.y), negate, 3);
    out[5] = repeat(scale.get(1) * 2, negate, 1);
    Scale many[2] = {{1.0}, {2.0}};
    thread Scale* last = &many[1];
    out[6] = repeat(many[1].get(), negate, 2) + repeat(last->get(v.x), negate, 1);
    Complex c = {v.x, v.y};
    Complex d = apply(c.times(c), Conjugate{});
    Complex e = rotated(c, Conjugate{});
    out[7] = d.re; out[8] = d.im; out[9] = e.re; out[10] = e.im;
    out[11] = repeat(scale.more().more().get(1) * scale.k, negate, 1);
}
"""
EXPECTED = [4 + 1, 4, 4 + 1, -2 - 9, -6 + 6, -8, -4 - 3, -3, -4, -3, 4, -18]


@pytest.mark.parametrize("target", TARGETS)
def test_the_result_of_an_object_decides_a_template_argument(tmp_path, target):
    out, _ = kernel_values(
        tmp_path,
        SOURCE,
        target,
        [("f", [0.0] * len(EXPECTED)), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == [float(value) for value in EXPECTED]


@pytest.mark.parametrize("argument", ("Scale{in[0]}", "make(in[0])"))
def test_member_calls_of_a_passed_object_are_lowered_in_metal_output(
    tmp_path, argument
):
    # CrossGL structures carry data only, so a call that stayed `op.get()` would name nothing.
    path = tmp_path / "object.metal"
    path.write_text(f"""
#include <metal_stdlib>
using namespace metal;
struct Scale {{ float k; float get() const {{ return k; }} }};
Scale make(float k) {{ return Scale{{k}}; }}
template <typename T, typename Op>
T add(T a, Op op) {{ return a + op.get(); }}
kernel void k(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {{
    out[0] = add(in[1], {argument});
}}
""")
    output = crosstl.translate(str(path), "metal", format_output=False)
    assert ".get(" not in output
    assert "Scale__get(op)" in output
