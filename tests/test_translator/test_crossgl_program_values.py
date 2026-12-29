"""CrossGL programs whose results are known: generic structures, enumerations with data, names and order of effects."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

# Name -> the declarations and the body of a kernel, and the integers it leaves in ``o``.
PROGRAMS = {
    "generic_writes": (
        """
        generic<T> struct Box { T a; int n; }
        generic<T> void inc(inout T x, T by) { x += by; }
        generic<T> void out3(out T x, T by) { x = by * T(3); }
        generic<T> void setb(inout Box<T> b, T v) { b.a = v; b.n += 1; }
        void plain(inout Box<int> b) { b.a += 1; }
        """,
        """
        int a = 1; inc<int>(a, 4); o[0] = a;
        float f = 1.0; inc(f, 2.0); o[1] = int(f);
        int c; out3(c, 5); o[2] = c;
        Box<int> b; b.a = 1; b.n = 0; setb<int>(b, 9); o[3] = b.a * 10 + b.n;
        setb(b, 7); o[4] = b.a * 10 + b.n;
        plain(b); o[5] = b.a * 10 + b.n;
        """,
        [5, 3, 15, 91, 72, 82],
    ),
    "generic_stacks": (
        """
        generic<T> struct Stack { T items[4]; int n; }
        generic<T> void push(inout Stack<T> s, T v) { s.items[s.n] = v; s.n += 1; }
        generic<T> T pop(inout Stack<T> s) { s.n -= 1; return s.items[s.n]; }
        generic<T> void twice(inout Stack<T> s, T v) { push<T>(s, v); push(s, v + v); }
        generic<T> void swap2(inout T a, inout T b) { T t = a; a = b; b = t; }
        generic<T, N> void fill(inout T a[N], T v) { for (int i = 0; i < N; i++) { a[i] = v + T(i); } }
        """,
        """
        Stack<int> s; s.n = 0; twice<int>(s, 5); o[0] = pop<int>(s) * 100 + pop<int>(s) * 10 + s.n;
        Stack<vec2> v; v.n = 0; twice<vec2>(v, vec2(1.0, 2.0)); o[1] = int(pop<vec2>(v).y); o[2] = v.n;
        int q[3]; q[0] = 1; q[1] = 2; q[2] = 3; swap2<int>(q[0], q[2]); o[3] = q[0] * 100 + q[1] * 10 + q[2];
        vec2 w = vec2(1.0, 2.0); swap2<float>(w.x, w.y); o[4] = int(w.x * 10.0 + w.y);
        fill<int, 3>(q, 4); o[5] = q[0] * 100 + q[1] * 10 + q[2];
        """,
        [1050, 4, 1, 321, 21, 456],
    ),
    "generic_results": (
        """
        generic<T> struct Box { T a; int n; }
        generic<T, U> struct Pair { T first; U second; }
        generic<T> Box<T> make(T v, int n) { return Box<T>(v, n); }
        generic<T> Box<T> make2(T v, int n) { return Box(v, n + 1); }
        generic<T, U> Pair<U, T> flip(Pair<T, U> p) { Pair<U, T> r; r.first = p.second; r.second = p.first; return r; }
        """,
        """
        Box<int> b; b.a = 1; b.n = 0; o[0] = b.a;
        Box<vec2> c = Box<vec2>(vec2(1.0, 2.0), 3); o[1] = int(c.a.y) + c.n;
        Box<float> d = make(1.5, 4); Box<int> e = make2<int>(7, 1); o[2] = int(d.a * 2.0) * 100 + d.n * 10 + e.n;
        let q = Pair(3, 4.5); let r = flip(q); o[3] = int(r.first * 10.0) + r.second;
        let g = Pair<Box<int>, float>(Box<int>(5, 6), 0.5); o[4] = g.first.a * 10 + g.first.n;
        Box<int> arr[2]; arr[0] = Box(1, 2); arr[1] = make(3, 4); o[5] = arr[1].a * 10 + arr[0].n;
        """,
        [1, 5, 342, 48, 56, 32],
    ),
    "type_names": (
        """
        float half2(float v) { return v * 0.25; }
        vec2 half2(vec2 v) { return v * 0.5; }
        int uint3(int a, int b) { return a - b; }
        generic<T> T float2(T x) { return x + x; }
        """,
        """
        o[0] = int(half2(8.0)); o[1] = int(half2(vec2(4.0, 6.0)).y); o[2] = uint3(7, 3);
        uvec3 u = uint3(1u, 2u, 3u); o[3] = int(u.z); o[4] = float2<int>(4); o[5] = float2(3);
        """,
        [2, 3, 4, 3, 8, 6],
    ),
    "nested_enumerations": (
        """
        struct P { float x; int y[2]; }
        enum Inner { A(int), B }
        enum Outer { X(Inner), Y { k: Inner, n: int }, Z(P), W(vec2, bool) }
        int g(Inner i) { return match i { Inner::A(q) => q, Inner::B => -1 }; }
        int f(Outer v) { return match v { Outer::X(i) => g(i), Outer::Y { k: i, n: m } => g(i) * m, Outer::Z(p) => p.y[1], Outer::W(v2, b) => b ? int(v2.y) : 0 }; }
        """,
        """
        P p; p.x = 1.0; p.y[0] = 4; p.y[1] = 8;
        o[0] = f(Outer::X(Inner::A(7))); o[1] = f(Outer::X(Inner::B)); o[2] = f(Outer::Y { k: Inner::A(3), n: 5 }); o[3] = f(Outer::Z(p)); o[4] = f(Outer::W(vec2(2.0, 3.0), true));
        """,
        [7, -1, 15, 8, 3],
    ),
    "enumerations_of_arrays": (
        """
        const int N = 3;
        struct P { float x; int y[2]; mat2 m; }
        enum Shape { Dot, Many(int[2]), Rec(P), Ref { a: vec3, n: uint }, Hal(half2, int) }
        int f(Shape v) { return match v { Shape::Dot => 1, Shape::Many(a) => a[0] + a[1], Shape::Rec(p) => p.y[1], Shape::Ref { a: q, n: m } => int(q.y) + int(m), Shape::Hal(h, i) => int(h.y) + int(i) }; }
        """,
        """
        P p; p.x = 1.0; p.y[0] = 4; p.y[1] = 8; int a[2]; a[0] = 5; a[1] = 6;
        o[0] = f(Shape::Dot); o[1] = f(Shape::Many(a)); o[2] = f(Shape::Rec(p)); o[3] = f(Shape::Ref { a: vec3(1.0, 2.0, 3.0), n: 4u }); o[4] = f(Shape::Hal(half2(1.0, 2.0), int(3)));
        """,
        [1, 11, 8, 6, 5],
    ),
    "named_members": (
        """
        struct P { float x; int y[2]; vec2 z; }
        struct Q { P p; int n; P r[2]; }
        int g(P p) { return p.y[1] * 10 + int(p.z.y); }
        P mk(int k) { return P { x: 2.0, y: {k, 7}, z: vec2(1.0, 2.0) }; }
        """,
        """
        o[0] = g(P { x: 1.0, y: {5, 6}, z: vec2(3.0, 4.0) }); o[1] = g(mk(3)); P d = P { y: {1, 2}, x: 1.0, z: vec2(3.0) }; o[2] = g(d);
        Q q = Q { p: mk(1), n: 3, r: {mk(4), mk(5)} }; o[3] = q.r[1].y[0]; o[4] = g(q.p) + q.n;
        o[5] = g(P(1.0, {5, 6}, vec2(1.0)));
        """,
        [64, 72, 23, 5, 75, 61],
    ),
    "shadowed_locals": (
        """
        int f(int v) { { int v = v + 1;
        v *= 2;
        }
        return v;
        }
        """,
        """
        int v = 1;
        { int v = 2;
        o[0] = v;
        { int v = v + 1;
        o[1] = v;
        } } o[2] = v;
        o[3] = f(7);
        for (int v = 0;
        v < 2;
        v++) { o[4 + v] = v;
        }
        """,
        [2, 3, 1, 7, 0, 1],
    ),
    "assignment_order": (
        """
        struct S { int v[3]; vec2 w; }
        int g = 0;
        int next() { g += 1; return g; }
        int bump(inout int n) { n += 2; return n; }
        int pure(int x) { return x * 2; }
        """,
        """
        int a[4]; a[0] = 0; a[1] = 0; a[2] = 0; a[3] = 0; int i = 0;
        a[i++] = i; o[0] = a[0] * 10 + a[1];
        a[next()] = next(); o[1] = a[1] * 100 + a[2] * 10 + g;
        int k = 1; a[k] = bump(k); o[2] = a[1] * 100 + a[3] * 10 + k;
        S s; s.v[0] = 0; s.v[1] = 0; s.v[2] = 0; s.w = vec2(1.0); k = 0; s.v[k] = (k = 2); o[3] = s.v[0] * 10 + s.v[2];
        k = 0; s.v[k++] += k + 5; o[4] = s.v[0] * 10 + s.v[1];
        k = 1; if (k > 0) a[--k] = k + 7; o[5] = a[0] * 10 + a[1];
        """,
        [0, 12, 33, 2, 50, 80],
    ),
    "matrix_relations": (
        """
        struct S { mat2 m; int k; }
        int calls = 0;
        mat2 next(int k) { calls += 1; return mat2(1.0, 2.0, 3.0, float(k)); }
        bool same(mat2 a, mat2 b) { return a == b; }
        int pick(bool b) { return b ? 7 : 9; }
        """,
        """
        mat2 m = mat2(1.0, 2.0, 3.0, 4.0); mat2 n = mat2(1.0, 3.0, 2.0, float(o[8] + 4)); mat2 t = next(4);
        o[0] = m == n ? 1 : 0; o[1] = all(m == n) ? 1 : 2; o[2] = any(m == n) ? 1 : 0;
        bool b = m != n; o[3] = b ? 5 : 6; if (!(m == n) && m != n) { o[4] = 3; }
        bool2x2 c = m == n; o[5] = (c[0][0] ? 1 : 0) + (c[0][1] ? 10 : 0) + (c[1][1] ? 100 : 0);
        o[6] = same(m, t) ? 1 : 0; o[7] = pick(m == n) + int(m * n == n * m) * 100;
        mat2 l = next(5); if (t == l) { o[8] = 1; } else { o[8] = 2; } o[9] = calls;
        mat2x3 w = mat2x3(1.0); o[10] = all(w <= mat2x3(1.0)) && w == mat2x3(1.0) ? 1 : 0;
        S s; s.m = m; s.k = 2; S u = s; o[11] = (s == u ? 4 : 0) + (any(m > n) ? 10 : 0);
        """,
        [0, 2, 1, 5, 3, 101, 1, 9, 2, 2, 1, 14],
    ),
    "matrix_constructors": (
        "",
        """
        int i = o[8] + 4; uint u = uint(i); vec2 v = vec2(1, i);
        mat2 n = mat2(1, 3, 2, i); mat2 k = mat2(i, u, 1.0, true); mat2 p = mat2(v, ivec2(i, 2)); mat2 q = mat2(i);
        mat3 r = mat3(ivec3(1, 2, 3), v, i, uvec3(7u, 8u, u)); mat3 s = mat3(v, 3, 4, ivec4(5, 6, 7, 8), i);
        o[0] = int(n[1][1]); o[1] = int(k[0].y) + int(k[1].y); o[2] = int(p[1].x); o[3] = int(q[1].y);
        o[4] = int(r[1].z) + int(r[2].z); o[5] = int(s[0].z) * 100 + int(s[1].x) * 10 + int(s[2].y);
        """,
        [4, 5, 4, 4, 8, 348],
    ),
    "overloads_and_literals": (
        """
        int k(int x) { return 1; } int k(uint x) { return 2; } int k(float x) { return 3; } int k(bool b) { return 7; }
        int k(vec2 v) { return 4; } int k(ivec2 v) { return 5; } int k(int x, int y) { return 6; }
        int g(float a, int b) { return 1; } int g(int a, float b) { return 2; } int g(float a, float b) { return 3; }
        int d(half x) { return 5; } int d(float x) { return 6; }
        const float C = 2.0;
        """,
        """
        o[0] = k(1); o[1] = k(-1.0); o[2] = k(2.0 * 3.0) * 10 + k(2 * 3); o[3] = d(1.0);
        o[4] = g(1.0, 2) * 100 + g(1, 2.0) * 10 + g(1.0, 2.0); o[5] = k(true) * 10 + k(C);
        o[6] = k(o[8] > 0 ? 1.0 : 2.0) * 10 + k(1u); o[7] = k(vec2(1.0)) * 100 + k(ivec2(1)) * 10 + k(1, 2);
        """,
        [1, 3, 31, 6, 123, 73, 32, 456],
    ),
    "constants_from_lengths": (
        """
        struct S { int a; float b; }
        const S LIST[2] = {S(1, 1.0), S(2, 2.0)};
        const int LEN = LIST.length();
        const int MORE = LIST.length() * 2 + 1;
        """,
        """
        int i = o[8]; int loc[LEN + 1]; loc[2] = 5; int big[MORE]; big[4] = 7;
        o[0] = LIST[i + 1].a; o[1] = LEN; o[2] = loc[i + 2]; o[3] = big[i + 4]; o[4] = MORE;
        """,
        [2, 2, 5, 7, 5],
    ),
    "macros": (
        """
        #define SQ(x) ((x) * (x)) // the square
        #define N 3
        #define MORE (N + 1)
        #define ALIAS MORE
        #define JOIN(a, b) a ## b
        #if MORE > 4 && defined(SQ)
        int pick() { return 1; }
        #elif N == 3
        int pick() { return 2; }
        #else
        int pick() { return 3; }
        #endif
        """,
        """
        int a[N]; a[N - 1] = 4; int xy = 8;
        o[0] = pick(); o[1] = SQ(N + 1); o[2] = MORE * 2; o[3] = ALIAS; o[4] = a[2] + JOIN(x, y);
        #ifdef HOST
        o[5] = 1;
        #else
        o[5] = 6;
        #endif
        """,
        [2, 16, 8, 4, 12, 6],
    ),
    "values_that_change_their_target": (
        """
        int total = 1;
        struct R { uint s; int k; }
        int next(int k) { total += k; return k * 10; }
        int up(inout int x) { x += 1; return 5; }
        int random(inout R r) { r.s = r.s * 3u + 1u; r.k += 1; return int(r.s & 7u); }
        """,
        """
        total += next(2); o[0] = total; total = 1; total *= next(3); o[1] = total;
        int l = 4; l += up(l); o[2] = l; int a[2] = {1, 2}; a[1] -= up(a[1]); o[3] = a[1];
        R r; r.s = 1u; r.k = 0; r.k += random(r); o[4] = r.k; r.s ^= uint(random(r)); o[5] = int(r.s);
        total = 1; total = next(5) + total; o[6] = total; int w = 7; w -= w = 2; o[7] = w;
        """,
        [23, 120, 10, -2, 5, 8, 56, 0],
    ),
    "traits_of_numbers_in_generic_structures": (
        """
        trait Numeric { fn add(self, other: Self) -> Self; fn mul(self, other: Self) -> Self; fn one() -> Self; }
        generic<T: Numeric> struct Pair { T a; T b; }
        generic<T, E> enum Result { Ok(T), Err(E) }
        enum MathError { Zero, Other }
        enum Op { Add, Mul, Swap, Norm }
        generic<T: Numeric + Copy> fn divide(a: T, b: T) -> Result<T, MathError> {
            if (b == T::zero()) { Result::Err(MathError::Zero) } else { Result::Ok(a / b) }
        }
        generic<T: Numeric> fn work(p: Pair<T>, q: Pair<T>, op: Op) -> Result<Pair<T>, MathError> {
            match op {
                Op::Add => Result::Ok(Pair { a: p.a.add(q.a), b: p.b.add(q.b) }),
                Op::Mul => Result::Ok(Pair { a: p.a.mul(q.a), b: p.b.mul(q.b) }),
                Op::Swap => { let r = Pair { a: p.b.mul(T::one()) - q.a, b: p.a }; Result::Ok(r) },
                Op::Norm => {
                    let m = p.a.mul(p.a) + p.b.mul(p.b);
                    match divide(T::one(), sqrt(m)) {
                        Result::Ok(i) => Result::Ok(Pair { a: p.a.mul(i), b: p.b.mul(i) }),
                        Result::Err(e) => Result::Err(e)
                    }
                }
            }
        }
        fn code(r: Result<Pair<float>, MathError>) -> int {
            match r {
                Result::Ok(v) => { return int(v.a * 100.0 + 0.5) + int(v.b * 10.0 + 0.5); },
                Result::Err(e) => { return -1; }
            }
        }
        """,
        """
        Pair<float> p = Pair { a: 3.0, b: 4.0 }; Pair<float> q = Pair { a: 1.0, b: 2.0 };
        Pair<float> z = Pair { a: 0.0, b: 0.0 };
        o[0] = code(work(p, q, Op::Add)); o[1] = code(work(p, q, Op::Mul));
        o[2] = code(work(p, q, Op::Swap)); o[3] = code(work(p, q, Op::Norm));
        o[4] = code(work(z, q, Op::Norm));
        """,
        [460, 380, 330, 68, -1],
    ),
}


def _program(name):
    declarations, body, expected = PROGRAMS[name]
    return (
        f"shader main {{\n{declarations}\nRWStructuredBuffer<int> o;\n"
        f"compute {{ @numthreads(1, 1, 1) void main() {{\n{body}\n}} }}\n}}\n",
        expected,
    )


def _translate(tmp_path, source, target, suffix=".cgl"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    return " ".join(code.split())


@pytest.mark.parametrize("target", [item for item in VALUE_TARGETS if item != "rust"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_a_program_leaves_its_results(tmp_path, name, target):
    source, expected = _program(name)
    [values] = kernel_values(
        tmp_path, source, target, [("i", [0] * len(expected))], 1, ".cgl"
    )
    assert values == expected


@pytest.mark.parametrize("target", ["directx", "metal", "opengl", "wgsl", "slang"])
def test_instances_of_a_generic_structure_have_one_name(tmp_path, target):
    code = _translate(tmp_path, _program("generic_stacks")[0], target)
    assert "Stack<" not in code
    declared = re.findall(r"\bstruct (Stack\w*)", code)
    assert len(declared) == len(set(declared)) == 2
    assert not set(re.findall(r"\bStack\w*", code)) - set(declared)


def test_a_call_with_type_arguments_keeps_what_the_function_writes(tmp_path):
    code = _translate(tmp_path, _program("generic_writes")[0], "vulkan")
    # The functions that write to an argument are part of ``main``, as they are without type arguments.
    assert "OpFunctionCall" not in code


@pytest.mark.parametrize("target", ["cuda", "hip", "metal", "opencl"])
def test_a_function_named_like_a_type_is_called(tmp_path, target):
    code = _translate(tmp_path, _program("type_names")[0], target)
    assert re.search(r"= uint3_\w*\(7, 3\)", code)
    assert not re.search(r"\bhalf2\(", code)


def test_an_enumeration_with_an_array_in_metal(tmp_path):
    code = _translate(tmp_path, _program("enumerations_of_arrays")[0], "metal")
    assert "Shape{Shape_Many, {a[0], a[1]}," in code
    assert "result." not in code


WGSL_SHADOWS = """
@group(0) @binding(0) var<storage, read_write> o: array<i32>;
fn f(p: i32) -> i32 { var v = p; { var v = v + 1; v = v * 2; return v; } }
@compute @workgroup_size(1) fn main() {
    let v = 3;
    { let v = v + 1; o[0] = v; }
    o[1] = v;
    o[2] = f(4);
}
"""


@pytest.mark.parametrize("target", ["cuda", "directx", "metal", "opencl", "slang"])
def test_a_local_of_wgsl_starts_from_the_outer_one(tmp_path, target):
    code = _translate(tmp_path, WGSL_SHADOWS, target, ".wgsl")
    # In C++ the new variable would be in scope of its own initializer.
    assert not re.search(r"\bint (\w+) = [^;]*\b\1\b", code), code


@pytest.mark.parametrize("target", ["vulkan", "directx", "slang"])
def test_a_local_of_wgsl_starts_from_the_outer_one_by_value(tmp_path, target):
    [values] = kernel_values(
        tmp_path, WGSL_SHADOWS, target, [("i", [0] * 3)], 1, ".wgsl"
    )
    assert values == [4, 3, 10]


@pytest.mark.parametrize("target", [item for item in VALUE_TARGETS if item != "rust"])
@pytest.mark.parametrize(
    "name, expected",
    [
        ("assignment_order", [10, 202, 303, 20, 80, 73]),
        ("values_that_change_their_target", None),
    ],
)
def test_glsl_evaluates_the_index_before_the_value(tmp_path, name, expected, target):
    declarations, body, same = PROGRAMS[name]
    declarations = re.sub(r"(struct \w+ {[^}]*})", r"\1;", declarations)
    source = (
        "#version 450\nlayout(local_size_x = 1) in;\n"
        f"layout(std430, binding = 0) buffer B {{ int o[]; }};\n{declarations}\nvoid main() {{\n{body}\n}}\n"
    )
    expected = expected or same
    [values] = kernel_values(
        tmp_path, source, target, [("i", [0] * len(expected))], 1, ".comp"
    )
    assert values == expected


SLANG_COMPOUND = """
RWStructuredBuffer<int> o;
struct S { int2 xy; };
int change(inout int2 v) { v = int2(10, 20); return 5; }
int change_member(inout S s) { s.xy = int2(10, 20); return 5; }
[shader("compute")] [numthreads(1, 1, 1)] void main() {
    int2 v = int2(1, 2); v.x += change(v); o[0] = v.x; o[1] = v.y;
    v = int2(1, 2); v.yx += change(v); o[2] = v.x; o[3] = v.y;
    S s; s.xy = int2(1, 2); s.xy += change_member(s); o[4] = s.xy.x; o[5] = s.xy.y;
}
"""


@pytest.mark.parametrize("target", [item for item in VALUE_TARGETS if item != "rust"])
def test_only_a_swizzle_of_slang_is_read_before_the_value(tmp_path, target):
    [values] = kernel_values(
        tmp_path, SLANG_COMPOUND, target, [("i", [0] * 6)], 1, ".slang"
    )
    # A single component and a member of a structure are read after the call, as slangc does.
    assert values == [15, 20, 6, 7, 15, 25]


WGSL_COMPOUND = """
@group(0) @binding(0) var<storage, read_write> o: array<i32>;
var<private> total: i32;
struct R { s: u32, k: i32 }
fn next(k: i32) -> i32 { total += k; return k * 10; }
fn up(x: ptr<function, i32>) -> i32 { *x += 1; return 5; }
fn random(r: ptr<function, R>) -> i32 { (*r).s = (*r).s * 3u + 1u; (*r).k += 1; return i32((*r).s & 7u); }
@compute @workgroup_size(1) fn main() {
    total = 1; total += next(2); o[0] = total; total = 1; total *= next(3); o[1] = total;
    var l = 4; l += up(&l); o[2] = l; var a = array<i32, 2>(1, 2); a[1] -= up(&a[1]); o[3] = a[1];
    var r: R; r.s = 1u; r.k = 0; r.k += random(&r); o[4] = r.k; r.s ^= u32(random(&r)); o[5] = i32(r.s);
    total = 1; total = next(5) + total; o[6] = total; var v = vec2i(1, 2); v.x += up(&l); o[7] = v.x * 100 + l;
}
"""


# WGSL section 9.2.4: ``e1 += e2`` reads the old value before ``e2``. naga reads ``a[1]`` after it.
@pytest.mark.parametrize(
    "target", [item for item in VALUE_TARGETS if item not in ("rust", "wgsl")]
)
def test_wgsl_reads_the_old_value_before_the_new_one(tmp_path, target):
    [values] = kernel_values(
        tmp_path, WGSL_COMPOUND, target, [("i", [0] * 8)], 1, ".wgsl"
    )
    assert values == [21, 30, 9, -3, 4, 1, 56, 610]


@pytest.mark.parametrize(
    "source, target, expected",
    [
        ("cgl", "opengl", "int assigned_0 = i; a[(i++)] = assigned_0;"),
        ("comp", "metal", "int index_0 = cgl_rule_wrap_postinc(i); a[index_0] = i;"),
    ],
)
def test_an_assignment_that_depends_on_the_order_is_split(
    tmp_path, source, target, expected
):
    body = "int a[2]; int i = 0; a[i++] = i; a[i] = 3; a[i - 1] += i; o[0] = a[0];"
    program = {
        "cgl": (
            f"shader main {{ RWStructuredBuffer<int> o; compute {{ void main() {{ {body} }} }} }}"
        ),
        "comp": (
            "#version 450\nlayout(std430, binding = 0) buffer B { int o[]; };\n"
            f"void main() {{ {body} }}"
        ),
    }[source]
    code = _translate(tmp_path, program, target, f".{source}")
    assert expected.replace("(i++)", "i++") in code.replace("(i++)", "i++")
    assert not re.search(r"(assigned|index)_1\b", code)


HLSL_MATRICES = """
RWStructuredBuffer<int> o : register(u0);
[numthreads(1, 1, 1)]
void main() {
    float2x2 m = float2x2(1, 2, 3, 4); float2x2 n = float2x2(1, 3, 2, o[8]);
    bool2x2 c = m < n; bool2x2 e = m == n; bool2x2 d = m >= n; float2x2 s = select(m < n, m, n);
    o[0] = c[0][1] ? 1 : 0; o[1] = all(m == n); o[2] = any(m == n) + any(m < n) * 10; o[3] = d[0][0];
    o[4] = int(s[1][0]) * 10 + int(s[0][1]); o[5] = (e._11 ? 1 : 0) + (e._22 ? 10 : 0); o[6] = any(m); o[7] = all(n);
}
"""


@pytest.mark.parametrize("target", [item for item in VALUE_TARGETS if item != "rust"])
def test_hlsl_compares_matrices_by_element(tmp_path, target):
    [values] = kernel_values(
        tmp_path, HLSL_MATRICES, target, [("i", [0] * 9)], 1, ".hlsl"
    )
    assert values == [1, 0, 11, 1, 22, 1, 1, 0, 0]


# DXC writes no SPIR-V for a comma between matrices, which orders the two calls in HLSL.
@pytest.mark.parametrize(
    "target", [item for item in VALUE_TARGETS if item not in ("rust", "directx")]
)
def test_compared_matrices_are_computed_once(tmp_path, target):
    source = """
    shader main {
        RWStructuredBuffer<int> o;
        int calls = 0;
        mat2 next(int k) { calls += 1; return mat2(1.0, 2.0, 3.0, float(k * calls)); }
        compute { void main() { if (next(4) == next(2)) { o[0] = 1; } if (next(1) != next(1)) { o[1] = 1; } o[2] = calls; } }
    }
    """
    [values] = kernel_values(tmp_path, source, target, [("i", [0] * 3)], 1, ".cgl")
    assert values == [1, 1, 4]


def test_a_matrix_comparison_kept_in_a_bool_of_hlsl_reads_the_first_element(tmp_path):
    source = HLSL_MATRICES.replace("o[0] =", "bool f = m == n; o[8] = f; o[0] =")
    [values] = kernel_values(tmp_path, source, "vulkan", [("i", [0] * 9)], 1, ".hlsl")
    assert values[8] == 1


def test_macros_of_the_host_choose_the_branch(tmp_path):
    source = "shader main { RWStructuredBuffer<int> o; compute { void main() {\n#if MODE > 1\no[0] = 5;\n#else\no[0] = 7;\n#endif\n} } }"
    path = tmp_path / "program.cgl"
    path.write_text(source, encoding="utf-8")
    chosen = {
        mode: crosstl.translate(str(path), "opengl", defines={"MODE": mode})
        for mode in ("1", "2")
    }
    assert "o[0] = 7;" in chosen["1"] and "o[0] = 5;" not in chosen["1"]
    assert "o[0] = 5;" in chosen["2"] and "o[0] = 7;" not in chosen["2"]


@pytest.mark.parametrize("target", ["metal", "cuda"])
def test_matrices_are_built_from_converted_columns(tmp_path, target):
    source, _expected = _program("matrix_constructors")
    code = _translate(tmp_path, source, target)
    make = {"metal": "float2", "cuda": "make_float2"}[target]
    assert f"float2x2({make}(1, 3), {make}(2, i))" in code
