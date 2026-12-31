"""Member functions of CUDA and HIP structures that have one version for constant objects and one for the others."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

SUFFIXES = [".cu", ".hip"]
# ``g()`` gives 1, and 2 for a constant object.
KIND = "struct S { int v; __device__ int g() { return 1; } __device__ int g() const { return 2; } };\ntypedef const S Fixed;\n"
OBJECTS = "S a{1}; const S c{1};"
# The declarations of an object, a call, and what the call gives.
CALLS = {
    "an object": ("", "a.g()", 1),
    "a constant": ("", "c.g()", 2),
    "const behind the type": ("S const x{1};", "x.g()", 2),
    "constexpr": ("constexpr S x{1};", "x.g()", 2),
    "a copy of a constant": ("S x = c;", "x.g()", 1),
    "an auto copy": ("auto x = c;", "x.g()", 1),
    "a constant auto copy": ("const auto x = a;", "x.g()", 2),
    "a reference": ("S& x = a;", "x.g()", 1),
    "a constant reference": ("const S& x = a;", "x.g()", 2),
    "an auto reference": ("auto& x = c;", "x.g()", 2),
    "a constant auto reference": ("const auto& x = a;", "x.g()", 2),
    "a pointer": ("S* x = &a;", "x->g()", 1),
    "a constant pointer": ("S* const x = &a;", "x->g()", 1),
    "a pointer to a constant": ("const S* x = &a;", "x->g()", 2),
    "a dereference": ("S const* x = &a;", "(*x).g()", 2),
    "a subscript": ("const S* x = &a;", "x[0].g()", 2),
    "an auto pointer": ("auto x = &c;", "x->g()", 2),
    "an array": ("S x[2] = {{1}, {2}};", "x[1].g()", 1),
    "a constant array": ("const S x[2] = {{1}, {2}};", "x[1].g()", 2),
    "a loop": ("const S x[2] = {{1}, {2}}; int s = 0; for (auto& e : x) s += e.g();", "s", 4),
    "a loop with copies": ("S x[2] = {{1}, {2}}; int s = 0; for (const auto e : x) s += e.g();", "s", 4),
    "two blocks": ("int s = 0; { const S x{1}; s += x.g(); } { S x{1}; s += 10 * x.g(); }", "s", 12),
    "a hidden name": ("int s = c.g(); { S c{1}; s += 10 * c.g(); }", "s + 100 * c.g()", 212),
    "an alias": ("Fixed x{1};", "x.g()", 2),
    "a cast": ("", "static_cast<const S&>(a).g()", 2),
    "a conditional": ("S b{1};", "(o[0] ? a : b).g()", 1),
    "a constexpr auto copy": ("constexpr auto x = S{1};", "x.g()", 2),
    "a conditional of pointers": ("auto x = o[0] ? &a : &c; auto y = o[0] ? &c : &a;", "x->g() * 10 + y->g()", 22),
    "a reference to a pointer to const": ("const S* p = &a; const S*& r = p; auto* x = o[0] ? &a : r;", "x->g()", 2),
    "a conditional receiver": ("const S* p = &a; const S*& r = p;", "(o[0] ? &a : r)->g()", 2),
    "a reference to a const pointer": ("S* const p = &a; S* const& r = p; auto* x = o[0] ? &a : r;", "x->g()", 1),
    "a pointer or null": ("auto* x = o[0] ? &c : nullptr;", "x->g()", 2),
    "null or a pointer": ("auto* x = !o[0] ? 0u : &c;", "(*x).g()", 2),
    "a named null": ("auto none = nullptr; auto x = !o[0] ? none : &c;", "x[0].g()", 2),
    "a separated zero literal": ("auto* x = o[0] ? &c : 0'0;", "x->g()", 2),
    "a mutable object or null": ("", "(o[0] ? &a : nullptr)->g()", 1),
    "a condition evaluated once": ("int i = 0; auto* x = ++i ? &c : nullptr;", "10 * i + x->g()", 12),
    "a const pointer and a pointer to const": ("const S* p = &a; S* const q = &a; S* const& r = q; auto* x = !o[0] ? p : r;", "x->g()", 2),
    "a constexpr array": ("constexpr S v[1] = {{1}}; auto* x = v;", "x->g()", 2),
    "a constexpr subarray": ("constexpr S v[1][1] = {{{1}}}; auto x = v[0];", "x->g()", 2),
    "a copy from a constexpr array": ("constexpr S v[1] = {{1}}; auto x = v[0];", "x.g()", 1),
    "a constant pointer to array elements": ("S v[1] = {{1}}; const auto x = v;", "x->g()", 1),
}  # fmt: skip
# What stands in front of a kernel, its statements, and what it stores in ``o[0]``.
PROGRAMS = {
    "two levels of pointers": (
        "",
        "S a{1}; const S* p = &a; S* q = &a; const S* const* cp = &p; S* const* mp = &q;"
        " auto* x = o[0] ? cp : mp; auto* y = o[0] ? mp : cp; o[0] = 10 * (*x)->g() + (*y)->g();",
        22,
    ),
    "a pointer alias and a nested conditional": (
        "typedef const S* View;",
        "S a{1}; View p = &a; View& r = p; auto* x = o[0] ? (o[0] ? &a : r) : nullptr; o[0] = x->g();",
        2,
    ),
    "the array of a constexpr object": (
        "struct T { S elements[2]; };",
        "constexpr T t{{{1}, {2}}}; auto* x = t.elements + 1; o[0] = x->g();",
        2,
    ),
    "a hidden constexpr array": (
        "",
        "constexpr S a[1] = {{1}}; auto* p = a; int s = p->g();"
        " { S a[1] = {{1}}; auto* q = a; s += 10 * q->g(); } auto* r = a; o[0] = s + 100 * r->g();",
        212,
    ),
    "parameters": (
        "__device__ int f(S s) { return s.g(); } __device__ int f1(const S s) { return s.g(); }"
        "__device__ int f2(S& s) { return s.g(); } __device__ int f3(const S& s) { return s.g(); }"
        "__device__ int f4(S* s) { return s->g(); } __device__ int f5(const S* s) { return s->g(); }",
        "S a{1}; o[0] = f(a) + 10 * f1(a) + 100 * f2(a) + 1000 * f3(a) + 10000 * f4(&a) + 100000 * f5(&a);",
        212121,
    ),
    "members": (
        "struct T { S s; const S t; __device__ int m() const { return s.g(); }"
        " __device__ int n() { return s.g() * 10 + t.g(); } };",
        "T x{{1}, {1}}; const T& c = x; o[0] = x.m() + 10 * x.n() + 1000 * c.s.g() + 10000 * x.s.g();",
        12122,
    ),
    "a member that is a pointer": (
        "struct T { S* s; const S* t; __device__ int m() const { return s->g() * 10 + t->g(); } };",
        "S a{1}; const T x{&a, &a}; o[0] = x.m();",
        12,
    ),
    "calls inside a member function": (
        "struct T { int v; __device__ int g() { return 1; } __device__ int g() const { return 2; }"
        " __device__ int m() const { return g(); } __device__ int n() { return g(); } };",
        "T x{1}; o[0] = x.m() * 10 + x.n();",
        21,
    ),
    "returned references": (
        "struct T { S s; __device__ const S& view() const { return s; } __device__ S& own() { return s; }"
        " __device__ S copy() const { return s; } };",
        "T x{{1}}; o[0] = x.view().g() * 100 + x.own().g() * 10 + x.copy().g();",
        211,
    ),
    "operator[]": (
        "struct A { int d[2]; __device__ int& operator[](int i) { return d[i]; }"
        " __device__ int operator[](int i) const { return d[i] + 100; } };"
        "__device__ int f(const A& a) { return a[1]; }",
        "A a{{1, 2}}; a[1] = 5; o[0] = a[1] * 1000 + f(a);",
        5105,
    ),
    "operator()": (
        "struct F { int v; __device__ int operator()(int a) { v += a; return v; }"
        " __device__ int operator()(int a) const { return v * a; } };",
        "F f{2}; const F c{5}; int first = f(1); o[0] = first * 1000 + c(2) * 10 + f(1);",
        3104,
    ),
    "unary and binary operators": (
        "struct V { int v; __device__ int operator+(int a) { return v + a; }"
        " __device__ int operator+(int a) const { return v - a; }"
        " __device__ int operator*() { return 1; } __device__ int operator*() const { return 2; } };",
        "V a{5}; const V c{5}; o[0] = (a + 1) * 1000 + (c + 1) * 100 + *a * 10 + *c;",
        6412,
    ),
    "a template": (
        "template <typename T> struct A { T d[2]; __device__ T& at(int i) { return d[i]; }"
        " __device__ T at(int i) const { return d[i] * 2; } };"
        "template <typename T> __device__ T f(const A<T>& a) { return a.at(1); }"
        "template <typename T> __device__ T g(A<T>& a) { return a.at(1); }",
        "A<int> a{{1, 2}}; a.at(1) = 3; o[0] = f(a) * 10 + g(a);",
        63,
    ),
    "a function that counts its calls": (
        "struct T { int v; __device__ int get() { v++; return v; } __device__ int get() const { return v; } };",
        "T a{1}; const T& r = a; int first = r.get(); int second = a.get(); o[0] = first * 100 + second * 10 + r.v;",
        122,
    ),
    "different parameters": (
        "struct T { int v; __device__ int h(int a) const { return 3; } __device__ int h(int a, int b) { return 4; }"
        " __device__ int h(int a, int b) const { return 5; } };",
        "T a{1}; const T c{1}; o[0] = a.h(1) * 100 + a.h(1, 2) * 10 + c.h(1, 2);",
        345,
    ),
}

# HIP refuses a ``mutable`` member.
MUTABLE = {
    "pointers to array members": (
        "struct O { S plain[1]; mutable S cache[1]; };",
        "const O x{{{1}}, {{1}}}; auto* p = x.plain; auto* q = x.cache; o[0] = 10 * p->g() + q->g();",
        21,
    ),
    "members of a constant": (
        "struct O { S plain; mutable S cache; };",
        "const O x{{1}, {1}}; o[0] = 10 * x.plain.g() + x.cache.g();",
        21,
    ),
    "members in a constant member function": (
        "struct O { S plain; mutable S cache; __device__ int m() const { return 10 * plain.g() + cache.g(); } };",
        "O x{{1}, {1}}; o[0] = x.m();",
        21,
    ),
    "a member of a mutable member": (
        "struct I { S s; const S t; }; struct O { I plain; mutable I cache; };",
        "const O x{{{1}, {1}}, {{1}, {1}}}; o[0] = 100 * x.plain.s.g() + 10 * x.cache.s.g() + x.cache.t.g();",
        212,
    ),
    "an array": (
        "struct O { S plain[2]; mutable S cache[2]; };",
        "const O x{{{1}, {1}}, {{1}, {1}}}; o[0] = 10 * x.plain[1].g() + x.cache[1].g();",
        21,
    ),
    "a structure from a template": (
        "template <class T> struct O { T plain; mutable T cache; };",
        "const O<S> x{{1}, {1}}; o[0] = 10 * x.plain.g() + x.cache.g();",
        21,
    ),
}


def stored(tmp_path, source, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += "\nfloat* o;\nvoid compute_main() { int v[1] = {1}; k(v); o[0] = v[0]; }\n"
    return run_on_host(tmp_path, code, {"o": [-1]})["o"]


def kernel(body):
    return f'\nextern "C" __global__ void k(int* o) {{ {body} }}\n'


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("before, call, value", CALLS.values(), ids=CALLS)
def test_the_version_that_a_call_takes(tmp_path, before, call, value, suffix):
    source = KIND + kernel(f"{OBJECTS} {before} o[0] = {call};")
    assert stored(tmp_path, source, suffix) == [value]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("before, body, value", PROGRAMS.values(), ids=PROGRAMS)
def test_programs_with_two_versions(tmp_path, before, body, value, suffix):
    assert stored(tmp_path, KIND + before + kernel(body), suffix) == [value]


@pytest.mark.parametrize("before, body, value", MUTABLE.values(), ids=MUTABLE)
def test_a_mutable_member_is_not_constant(tmp_path, before, body, value):
    assert stored(tmp_path, KIND + before + kernel(body), ".cu") == [value]
