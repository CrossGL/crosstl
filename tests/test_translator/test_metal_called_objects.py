"""Metal objects that are called at once: ``Scale{k}(x)``, ``make(k)(x)`` and ``scale.more()(x)``."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Difference { float k; float operator()(float x) const { return x - k; } };
Difference difference(float k) { return Difference{k}; }
struct Sum {
    float k;
    float operator()(float x) const { return x + k; }
    Sum more() const { return Sum{k + 1}; }
    Sum more(float d) const { return Sum{k + d}; }
    float twice(float x) const { return more()(x) * 2; }
    float all(float x) const { return Sum{x}(x) + this->more()(x) + difference(x)(x) + (*this)(x); }
    Sum next() { k += 1; return Sum{k}; }
    float step(float x) { float a = next()(x); return a + next()(x); }
};
struct Typed {
    float k;
    template <typename T> T operator()(T x) const { return x + T(k); }
    Sum sum() const { return Sum{k}; }
};
struct Line {
    float a, b;
    Line(float x) : a(x), b(x * 2) { b += 1; }
    float operator()(float x) const { return x * a + b; }
    float operator()(float2 x) const { return x.x + x.y; }
};
struct Curried { float k; Sum operator()(float x) const { return Sum{k + x}; } };
template <typename T> struct Product {
    T k;
    T operator()(T x) const { return k * x; }
    Product<T> up() const { return Product<T>{k + 1}; }
};
Sum sum(float k) { return Sum{k}; }
float counted(thread float& count) { count += 1; return count; }
Typed typed(float k) { return Typed{k}; }
template <typename T> Product<T> product(T k) { return Product<T>{k}; }
template <typename F> float run(F f, float x) { return f.more()(x) + F{x}(x); }

kernel void objects(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    float2 v = float2(in[0], in[1]);
    Sum half_more{0.5};
    Curried curried{1};
    float count = 0;
    BODY
}
"""
CASES = {
    "temporaries": [
        ("Sum{v.x}(v.y)", 3),
        ("1 + Sum{v.x}(v.y) * Sum{2}(v.x)", 10),
        ("1 + Line(v.x)(v.y)", 6),
        ("max(Sum{v.x}(v.y), sum(v.x)(1))", 3),
    ],
    "results": [
        ("sum(v.x)(v.y)", 3),
        ("sum(sum(v.x)(1))(sum(2)(v.y))", 6),
        ("sum(v.x).more()(v.y)", 4),
        ("curried(v.x)(v.y) + Curried{v.x}(v.y)(2)", 9),
    ],
    "members": [
        ("half_more.more()(v.x)", 2.5),
        ("half_more.more(3)(v.x)", 4.5),
        ("half_more.more().more()(v.y)", 4.5),
        ("half_more.twice(v.x) + half_more.all(v.x)", 5 + 2 + 2.5 + 0 + 1.5),
    ],
    "templates": [
        ("1 + Typed{v.x}(v.y)", 4),
        ("typed(v.x)(v).y + typed(1).sum()(v.x)", 5),
        ("Product<float>{v.x}(v.y) + product(v.y).up()(v.x)", 5),
        ("run(half_more, v.x)", 4.5),
    ],
    "named operators": [
        ("sum(v.x).operator()(v.y)", 3),
        ("1 + Sum{v.x}.operator()(v.y)", 4),
        ("half_more.more().operator()(v.x)", 2.5),
        ("1 + typed(1).operator()(3)", 5),
    ],
    "overloads": [
        ("1 + Line{v.x}(v)", 4),
        ("1 + Line{v.x}(int(v.y))", 6),
        ("half_more.step(v.y)", 3.5 + 4.5),
        ("half_more.next()(v.x)", 4.5),
    ],
    "order": [
        ("Sum{counted(count)}(counted(count) * 10) * 100 + count", 2102),
        ("Line(counted(count))(counted(count) * 10) + 0.5", 127.5),
        ("sum(counted(count))(counted(count) * 10)", 65),
        ("Difference{counted(count) * 10}(counted(count))", -62),
    ],
}


def _source(name):
    body = "\n    ".join(
        f"out[{index}] = {expression};"
        for index, (expression, _) in enumerate(CASES[name])
    )
    return SOURCE.replace("BODY", body)


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("target", TARGETS)
def test_an_object_can_be_called_where_it_is_made(tmp_path, target, name):
    out, _ = kernel_values(
        tmp_path,
        _source(name),
        target,
        [("f", [0.0] * 4), ("f", [1.0, 2.0])],
        groups=1,
    )
    assert list(out) == [float(value) for _, value in CASES[name]]


@pytest.mark.parametrize("name", CASES)
def test_metal_output_calls_the_lowered_operator(tmp_path, name):
    path = tmp_path / "objects.metal"
    path.write_text(_source(name))
    text = crosstl.translate(str(path), backend="metal", format_output=False)
    assert ".operator_call" not in text and "operator()" not in text


def test_a_called_object_has_to_be_a_function_object(tmp_path):
    path = tmp_path / "objects.metal"
    path.write_text(
        _source("results")
        .replace("sum(v.x)(v.y)", "plain(v.x)(v.y)")
        .replace("kernel void", "float plain(float x) { return x; }\nkernel void")
    )
    with pytest.raises(ValueError, match="plain"):
        crosstl.translate(str(path), backend="metal", format_output=False)
