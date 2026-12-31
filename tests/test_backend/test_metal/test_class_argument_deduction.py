"""``Pair p(1.5f, 2.0f);`` of a class template, whose arguments C++17 deduces from the constructor's."""

import pytest

from tests.metal_case_helpers import CASE_TARGETS, check_cases

DECLARATIONS = """
template <typename T> struct Pair {
    T a; T b;
    Pair(T x, T y) : a(x), b(y) {}
    T sum() const { return a + b; }
};
template <typename T> T product(Pair<T> p) { return p.a * p.b; }
template <typename T> T doubled(T v) { Pair p(v, v); return p.sum(); }
template <typename T> struct Guided { T a; T b; Guided(T x, T y) : a(x), b(y) {} T sum() const { return a + b; } };
Guided(int, int) -> Guided<float>;
template <typename T> struct Box { T v; };
template <typename T> Box(T) -> Box<T>;
template <typename A, typename C = int> struct Mixed {
    A a; C c;
    Mixed(A x) : a(x), c(7) {}
    Mixed(A x, C y) : a(x), c(y) {}
};
template <typename T, int N> struct Wide { vec<T, N> v; Wide(vec<T, N> x) : v(x) {} T last() const { return v[N - 1]; } };
template <typename T> struct Local { thread T* p; Local(thread T* q) : p(q) {} T get() const { return *p; } };
template <typename T> struct Stored { device T* p; Stored(device T* q) : p(q) {} T get(int i) const { return p[i]; } };
"""
CASES = {
    "parentheses": ("Pair p(1.5f, 2.0f); o[0] = p.sum();", [3.5]),
    "braces": ("Pair p{3, 4}; o[0] = p.sum() / 2;", [3]),
    "expressions": ("o[0] = Pair(1, 2).sum() + Pair{1.5f, 2.0f}.sum();", [6.5]),
    "an initializer": ("Pair p = Pair(1.5f, 2.0f); o[0] = p.sum();", [3.5]),
    "a braced initializer": ("Pair p = {1.5f, 2.0f}; o[0] = p.sum();", [3.5]),
    "copies": (
        "Pair p(1.5f, 2.0f); Pair q = p; Pair r(q); q.a = 5; o[0] = p.sum() + q.sum() + r.sum();",
        [14],
    ),
    "a constant": ("const Pair p(1.5f, 2.0f); o[0] = p.sum();", [3.5]),
    "inside a template": ("o[0] = doubled(4) + doubled(1.5f);", [11]),
    "auto": ("auto p = Pair(1.5f, 2.0f); o[0] = p.sum();", [3.5]),
    "an argument": ("o[0] = product(Pair(3, 4)) + product(Pair(1.5f, 2.0f));", [15]),
    "a guide before the constructor": (
        "Guided p(3, 4); Guided q(1.5f, 2.5f); Guided r(3u, 4u);"
        " o[0] = p.sum() / 2; o[1] = q.sum(); o[2] = r.sum() / 2;",
        [3.5, 4, 3],
    ),
    "a guide of an aggregate": ("Box b{3.5f}; o[0] = b.v;", [3.5]),
    "default arguments": (
        "Mixed d(1.5f); Mixed e(2, 2.5f); o[0] = d.a + d.c + e.a + e.c;",
        [13],
    ),
    "a vector's type and size": ("Wide w(float3(1, 2, 3)); o[0] = w.last();", [3]),
    "a pointer": ("float x = 3; Local r(&x); o[0] = r.get();", [3]),
}


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_arguments_come_from_constructors_and_guides(tmp_path, target):
    check_cases(tmp_path, target, DECLARATIONS, CASES)


@pytest.mark.parametrize("target", CASE_TARGETS)
def test_a_class_that_holds_a_buffer(tmp_path, target):
    cases = {"device": ("o[1] = 6; Stored r(o); o[0] = r.get(1);", [6, 6])}
    check_cases(tmp_path, target, DECLARATIONS, cases)
