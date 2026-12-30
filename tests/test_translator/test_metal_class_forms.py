"""C++ forms of structures and functions that Metal input refused: every target computes what clang does.

A member of a nested structure's type, results after ``->``, arrays whose length is the structure's own constant, methods
that return ``*this`` in chains, and functions that return one of their references.
"""

import re

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalStructMethodError
from crosstl.translator.semantics import WrittenCallError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

NESTED = """
struct Outer { struct Inner { int k; float a[2]; }; Inner parts[3]; Inner one; float w; };
void run(device float* o, uint i) {
    Outer x;
    for (int j = 0; j < 3; j++) { x.parts[j].k = j; x.parts[j].a[0] = j; x.parts[j].a[1] = 10 + j; }
    x.one.k = 5;
    thread Outer::Inner& p = x.parts[i % 3];
    p.a[p.k & 1] += 1.5f;
    const thread Outer::Inner& q = x.parts[1];
    int z = 1;
    o[i] = p.a[p.k & 1] + q.a[1] + x.parts[z].k * 100 + x.one.k * 1000;
}
"""
TRAILING = """
template <typename T> auto twice(T v) -> T { return v + v; }
template <typename T, typename U> auto mixed(T v, U w) -> decltype(v + w) { return v + w; }
template <typename T> auto both(T v) -> vec<T, 2> { return vec<T, 2>(v, v + 1); }
auto plain(float v) -> float;
auto plain(float v) -> float { return v * 3; }
struct Scale {
    float v;
    auto get() const thread -> float { return v; }
    template <typename U> auto as(U u) const thread -> U { return U(v) + u; }
    auto operator()(float x) const thread -> float { return x * v; }
};
void run(device float* o, uint i) {
    Scale s{2.5f};
    o[i] = twice(float(i)) + twice(int(i)) + plain(1.5f) + mixed(int(i), 0.5f) + both(float(i)).y + both(2).x
         + s.get() * 10 + s.as(3) * 100 + s(2.0f) * 1000;
}
"""
EXTENTS = """
struct Sums {
    static constexpr constant int N = 6; float d[N];
    float sum() const thread { float s = 0; for (int i = 0; i < N; i++) s += d[i]; return s; }
};
struct Half { static constexpr constant int M = Sums::N * 2; int k[M / 3]; };
template <typename T, int K> struct Held { static constexpr constant int N = K + 1; T d[N]; };
struct Pair { static constexpr constant int L = 2; struct Inner { float t[L]; } in[L]; };
void run(device float* o, uint i) {
    Sums s; for (int j = 0; j < Sums::N; j++) s.d[j] = j + int(i);
    Half h; for (int j = 0; j < 4; j++) h.k[j] = j;
    Held<float, 2> g; g.d[0] = 1; g.d[1] = 2; g.d[2] = i;
    Pair p; p.in[1].t[1] = 4;
    o[i] = s.sum() + h.k[3] * 100 + Half::M * 1000 + g.d[2] + p.in[1].t[1] * 10000;
}
"""
CHAINED = """
struct Chain {
    float v;
    thread Chain& add(float x) thread { v += x; return *this; }
    thread Chain& mul(float x) thread { if (x == 0) return *this; v *= x; return (*this); }
    float get() const thread { return v; }
};
template <typename T> struct Total { T sum; thread Total<T>& push(T x) thread { sum += x; return *this; } };
struct Holder { Chain items[2]; int n; };
void run(device float* o, uint i) {
    Chain c; c.v = i;
    c.add(1).mul(2);
    thread Chain& r = c.add(1);
    r.mul(3);
    if (i > 0) c.add(1).mul(2); else c.mul(4).add(1);
    float g = c.add(0.5f).mul(2).get() + c.v;
    Holder h; h.items[0].v = 1; h.items[1].v = 2; h.n = 1;
    h.items[h.n].add(3).mul(2);
    if (h.items[0].add(1).get() > 1.5f) g += 100;
    thread Chain* p = &h.items[0];
    p->add(4).add(5);
    Total<float> a; a.sum = 0; a.push(1).push(2).push(3);
    for (int j = 0; j < 2; j++) a.push(j).push(1);
    for (int j = 0; j < 2; j++) a.push(j);
    float most = max(g, 1.0f) + c.add(1).get();
    if (g > 1 && most > 0) most += c.add(2).get();
    o[i] = most * h.items[1].add(1).v + h.items[0].v * 10000 + a.sum * 100000;
}
"""
CHOSEN = """
struct Part { float2 v; float w; };
thread float& big(thread float& a, thread float& b) { return a > b ? a : b; }
thread float& pick(thread float& a, thread float& b, int i) { if (i == 0) return a; return b; }
thread float& same(thread float& a) { return a; }
thread float& part(thread Part& p, thread float& o, bool c) { if (c) { return p.w; } else { return o; } }
void bump(thread float& x) { x = x * 2 + 1; }
void run(device float* o, uint i) {
    float g = 2.0f, h = i;
    big(g, h) += 1.5f;
    pick(g, h, i & 1) *= 3;
    same(h) -= 1;
    Part p; p.v = float2(1, 2); p.w = 5;
    part(p, g, i > 1) = 9;
    big(g, h)++;
    bump(big(g, h));
    thread float& r = big(p.w, g);
    r += 0.5f;
    o[i] = g - h * 100 + p.w * 1000;
}
"""
FORMS = {
    "nested": (NESTED, [5112.5, 5125, 5114.5, 5112.5]),
    "trailing": (TRAILING, [5533, 5539, 5545, 5551]),
    "extents": (EXTENTS, [52315, 52322, 52329, 52336]),
    "chained": (CHAINED, [1114444, 1114004, 1115060, 1116116]),
    "chosen": (CHOSEN, [5121.5, 4821.5, 8765.5, 6702]),
}
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = """
kernel void f(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) { run(o, i); }
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("form", sorted(FORMS))
def test_every_target_computes_what_clang_does(tmp_path, form, target):
    source, expected = FORMS[form]
    found = kernel_values(
        tmp_path, HEADER + source + KERNEL, target, [("f", [0.0] * 4)], 4
    )
    assert list(found[0]) == pytest.approx(expected)


def _metal(tmp_path, source):
    path = tmp_path / "shader.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), "metal", format_output=False)


CALLS = """
struct Chain {{
    float v;
    thread Chain& add(float x) thread {{ v += x; return *this; }}
    float get() const thread {{ return v; }}
}};
kernel void f(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    Chain c; c.v = i; float g = 1;
    {}
}}
"""


@pytest.mark.parametrize(
    "statement",
    [
        "o[i] = c.v + c.add(1).get();",  # Clang reads ``c.v`` first.
        "o[i] = i > 1 && c.add(1).get() > 2 ? 1 : 0;",
        "while (c.add(1).get() < 5) g += 1; o[i] = g;",
        "o[i] = g++ + c.add(g).get();",
        "o[c.add(1).get() > 2 ? 1 : 0] = c.v;",
    ],
)
def test_a_chain_that_may_not_come_first_is_refused(tmp_path, statement):
    with pytest.raises(MetalStructMethodError, match="Chain::add"):
        _metal(tmp_path, CALLS.format(statement))


@pytest.mark.parametrize(
    "use", ["bump(g) += 3;", "bump(bump(g));", "thread float& r = bump(g); r += 1;"]
)
def test_a_reference_that_a_changing_function_returns_is_refused(tmp_path, use):
    """The write went to a copy of the returned value in GLSL, and nothing reported it."""
    source = (
        "thread float& bump(thread float& x) { x = x * 2 + 1; return x; }\n"
        "kernel void f(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
        f"    float g = i; {use} o[i] = g;\n}}\n"
    )
    with pytest.raises(WrittenCallError, match="bump"):
        _metal(tmp_path, source)


def test_metal_keeps_the_choice(tmp_path):
    code = re.sub(r"\s+", " ", _metal(tmp_path, CHOSEN + KERNEL))
    assert "(g > h ? g : h) += 1.5" in code
