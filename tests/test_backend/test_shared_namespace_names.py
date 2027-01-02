"""CUDA and HIP sources whose namespaces, functions and templates share names.

The importers declare the members of every namespace at program scope. A name that two namespaces declare was refused,
and ``n::K`` in a function with a local ``K`` read the local. The expected values come from clang++.
"""

from __future__ import annotations

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [target for target in VALUE_TARGETS if target != "rust"]
SUFFIXES = (".cu", ".hip")

NAMESPACES = """
constexpr int K = 1;
namespace n {
constexpr int K = 3;
struct T { int q; __device__ int m() { return q + K; } };
namespace in {
constexpr int K = 4;
__device__ int f(int a) { return a + K; }
struct T { float K; };
}
__device__ int f(int a) { return in::f(a) * K; }
__device__ int late(int a);
}
namespace sh = n::in;
namespace n::in { __device__ int g(int K) { return K * 10 + n::K; } }
__device__ int n::late(int a) { return f(a) - ::K; }
__global__ void k(float* o) {
  o[0] = n::f(1) + sh::f(2) * 100;
  o[1] = K + n::K * 10 + n::in::K * 100 + ::K * 1000;
  n::T t; t.q = 5;
  n::in::T u; u.K = 0.5f;
  o[2] = t.m() + u.K;
  o[3] = sh::g(2) + n::late(3);
}
"""

NESTED = """
constexpr int K = 9;
namespace Ns::Abc { constexpr int K = 3; }
namespace NS::MID::INNER { constexpr int K = 5; }
namespace short_name = ::NS::MID;
namespace Ns::Abc { __device__ int value() { return K; } }
namespace outer {
namespace left::right { constexpr int L = 7; }
__device__ int read_l() { using namespace left::right; return L; }
}
__global__ void k(float* o) {
  o[0] = Ns::Abc::K * 10 + K;
  o[1] = ::NS::MID::INNER::K * 10 + Ns::Abc::value();
  o[2] = short_name::INNER::K;
  o[3] = outer::read_l() * 10 + outer::left::right::L;
}
"""

HIDDEN = """
constexpr int K = 2;
namespace n { constexpr int K = 10; __device__ int f(int a) { return a + K; } }
__global__ void k(float* o) {
  int K = 3, f = 5;
  o[0] = n::K * 100 + K;
  o[1] = n::f(f) + ::K;
  for (int K = 0; K < 2; K++) o[2] += n::K + K;
  { using n::K; o[3] = K; }
}
"""

DIRECTIVES = """
namespace a { enum { E = 1, F }; constexpr int K = 10; }
namespace b { enum { E = 3 }; enum class K : int { F = 9 }; }
namespace c { using namespace a; __device__ int f() { return K + E; } }
inline namespace v1 { __device__ int f() { return 7; } }
__device__ int first() { using namespace a; return E; }
__device__ int second() { using namespace b; return E; }
__device__ int third() { using c::f; return f(); }
__global__ void k(float* o) {
  o[0] = first() * 10 + second();
  o[1] = third() + a::F;
  o[2] = f() + c::K;
  o[3] = int(b::K::F);
}
"""

LAMBDAS = """
constexpr int N = 5;
template <class F> __device__ int twice(F f, int x) { return f(x) + f(x + 1); }
__global__ void k(float* o) {
  int n = 0, M = 2;
  auto scaled = [=](int x) { return x * M; };
  auto count = [&](int x) { n += x; return n; };
  M = 4;
  auto both = [&](int x) { return count(x) + scaled(x) + M; };
  { int M = 100, n = 7; o[0] = both(1) + M + n; }
  auto listed = [scaled, &count](int y) { return scaled(y) - count(1); };
  o[1] = twice(listed, 3);
  auto global = [](int x) { return x * N; };
  { float N = 0.5f; o[2] = global(2) + N; }
  o[3] = n;
}
"""

TEMPLATE_PARAMETERS = """
struct T { float a; float b; };
template <class T> __device__ T sum(T x, T y) { return x * y + x; }
__global__ void k(float* o) {
  T t; t.a = 1.5f; t.b = 2.0f;
  o[0] = sum(t.a, t.b);
  o[1] = sum(3, 4);
}
"""

FUNCTIONS = """
namespace a {
struct T { float v; };
__device__ float f(const T& t) { return t.v * 2.0f; }
}
namespace b {
struct T { int v; };
__device__ float f(T t) { return float(t.v) + 100.0f; }
}
__device__ float f(float x, float y) { return x - y; }
namespace c { __device__ float g(int x) { return x + 0.25f; } }
__device__ float g(float x, float y) { return x * y; }
using namespace c;
__global__ void k(float* o) {
  a::T s; s.v = 1.5f;
  b::T t; t.v = 5;
  o[0] = f(s);
  o[1] = f(t);
  o[2] = f(4.0f, 1.0f) + g(2);
  { int f = 4; o[3] = f + b::f(t) + g(1.5f, 2.0f); }
}
"""

LOCALS = """
constexpr int LENGTH = 3;
namespace n { struct T { int q; }; }
template <typename T> __device__ auto twice(T v) -> T { T w = v + v; return w; }
template <typename T, int N> __device__ T last(const T (&t)[N]) { return t[N - 1]; }
__global__ void k(float* o) {
  { float t[LENGTH] = {1.0f, 2.0f, 4.0f}; for (float v : t) o[0] += v; o[2] = last(t); }
  { float t[5] = {1.0f, 1.0f, 1.0f, 1.0f, 8.0f}; for (auto& v : t) { v += 1.0f; o[1] += v; } o[2] += last(t); }
  n::T t; t.q = 3;
  o[3] = twice(t.q) + twice(0.5f);
}
"""

ALIASED_BASES = """
struct Base { int q; __device__ int twice() const { return q * 2; } };
using First = Base;
typedef First Second;
template <typename X> struct Box { X x; };
using FloatBox = Box<float>;
struct A : First { int r; };
struct B : Second { float s; __device__ float all() const { return s + q + twice(); } };
struct C : FloatBox { int n; };
__global__ void k(float* o) {
  A a; a.q = 3; a.r = 4;
  B b; b.q = 5; b.s = 0.5f;
  C c; c.x = 2.5f; c.n = 2;
  o[0] = a.q + a.r + a.twice();
  o[1] = b.all();
  o[2] = c.x * c.n;
}
"""

PROGRAMS = {
    "namespaces": (NAMESPACES, [615, 1431, 8.5, 43]),
    "nested": (NESTED, [39, 53, 5, 77]),
    "hidden": (HIDDEN, [1003, 17, 21, 10]),
    "directives": (DIRECTIVES, [13, 13, 17, 9]),
    "lambdas": (LAMBDAS, [114, 9, 10.5, 3]),
    "template-parameters": (TEMPLATE_PARAMETERS, [4.5, 15, 0, 0]),
    "functions": (FUNCTIONS, [3, 105, 5.25, 112]),
    "locals": (LOCALS, [7, 17, 13, 7]),
    "aliased-bases": (ALIASED_BASES, [13, 15.5, 5, 0]),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("name", PROGRAMS)
def test_shared_names_stay_apart(tmp_path, name, suffix, target):
    source, expected = PROGRAMS[name]
    options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    values = [("f", [0, 0, 0, 0])]
    (found,) = kernel_values(
        tmp_path, source, target, values, 1, suffix=suffix, **options
    )
    assert found == expected


MEMBERS = """
namespace n { constexpr int M = 7; }
template <class T, int K> struct V { T M; __device__ T get(); };
template <class T, int K> __device__ T V<T, K>::get() { return n::M * 10 + M + K; }
struct A { int M; struct B { int q; __device__ int f(); }; };
__device__ int A::B::f() { return n::M + q; }
struct E { enum { M = 2 }; __device__ int g(); };
__device__ int E::g() { return n::M * M; }
__global__ void k(int* o) {
  V<int, 3> v; v.M = 1;
  A::B b; b.q = 2;
  E e;
  o[0] = v.get(); o[1] = b.f(); o[2] = e.g(); o[3] = n::M;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_members_of_structures_hide_a_namespace_in_functions_defined_outside(
    tmp_path, suffix
):
    result = kernel_values(
        tmp_path,
        MEMBERS,
        "vulkan",
        [("i", [0] * 4)],
        1,
        suffix=suffix,
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert result[0] == [74, 9, 14, 7]
