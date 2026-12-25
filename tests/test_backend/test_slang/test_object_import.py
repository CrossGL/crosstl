"""Slang structures with code of their own: constructors, properties, operators, generics, extensions and ``Atomic<T>``.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import re

import pytest

from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_backend.test_slang.test_codegen import (
    generate_code,
    parse_code,
    tokenize_code,
)
from tests.test_translator.test_memory_views import _results

PROGRAMS = {
    "constructors": (
        """RWStructuredBuffer<int> o;
struct S {
    int secret;
    float w = 2.0;
    __init(int x, int y) {
        secret = x * 2 + y;
        w = 3.0;
    }
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    S s = S(9, 1);
    o[0] = s.secret;
    o[1] = int(s.w);
    S t = {4, 2};
    o[2] = t.secret;
}
""",
        [19, 3, 10],
    ),
    "member_defaults": (
        """RWStructuredBuffer<int> o;
struct P {
    int a = 4;
    int b;
    float c = 1.5;
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    P p = {};
    o[0] = p.a;
    o[1] = p.b;
    o[2] = int(p.c * 2);
    P q = {7};
    o[3] = q.a + q.b;
}
""",
        [4, 0, 3, 7],
    ),
    "properties": (
        """RWStructuredBuffer<int> o;
struct S {
    int v;
    property int half {
        get { return v / 2; }
        set { v = newValue * 2; }
    }
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    S s;
    s.v = 9;
    o[0] = s.half;
    s.half = 7;
    o[1] = s.v;
    s.half += 1;
    o[2] = s.v;
}
""",
        [4, 14, 16],
    ),
    "subscripts": (
        """RWStructuredBuffer<int> o;
struct S {
    int v;
    __subscript(int i)->int {
        get { return v + i; }
        set { v = newValue - i; }
    }
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    S s;
    s.v = 9;
    o[0] = s[3];
    s[2] = 20;
    o[1] = s.v;
}
""",
        [12, 18],
    ),
    "generic_subscripts_and_interfaces": (
        """RWStructuredBuffer<int> o;
static const int W = 3;
typealias Row<T, let N : int> = Array<T, N>;
struct Grid<T, let R : int, let C : int> {
    T d[R * C];
    __subscript(int r, int c)->T {
        get { return d[r * C + c]; }
        set { d[r * C + c] = newValue; }
    }
    static Grid<T, R, C> filled(T x) {
        Grid<T, R, C> g;
        for (int i = 0; i < R * C; i++) g.d[i] = x;
        return g;
    }
} interface IOp { static int run(int a, int b); };
struct Add : IOp {
    static int run(int a, int b) { return a + b; }
};
struct Mul : IOp {
    static int run(int a, int b) { return a * b; }
};
int fold<Op : IOp, let N : int>(int v[N]) {
    int r = v[0];
    for (int i = 1; i < N; i++) r = Op.run(r, v[i]);
    return r;
}
[shader("compute")][numthreads(1, 1, 1)] void main() {
    var g = Grid<int, 1 + 1, W>.filled(4);
    g[1, 2] = 9;
    g[0, 0] += 2;
    o[0] = g[1, 2];
    o[1] = g[0, 0];
    o[2] = g.d[1];
    Row<int, 2> r = {5, 6};
    o[3] = r[1];
    int v[4] = {1, 2, 3, 4};
    o[4] = fold<Add>(v);
    o[5] = fold<Mul, 4>(v);
}
""",
        [9, 6, 4, 6, 10, 24],
    ),
    "generic_structures_and_static_members": (
        """RWStructuredBuffer<int> o;
struct Lim {
    static const int N = 3;
    static const float3 dir = float3(1, 2, 3);
    int a[N];
    int sum() {
        int s = 0;
        int c[N];
        for (int i = 0; i < N; i++) {
            c[i] = a[i];
            s += c[i];
        }
        return s + int(dir.y);
    }
};
struct Box<T, let M : int> {
    static const int size = M * 2;
    T v;
    __init(T x) { v = x; }
    T get() { return v; }
    U conv<U : __BuiltinArithmeticType>(U k) { return k; }
    int own<let J : int>() { return J + M; }
};
T pick<T>(Box<T, 3> b) { return b.get(); }
typealias FB = Box<int, 5>;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    Lim l;
    l.a[0] = 4;
    l.a[1] = 5;
    l.a[2] = 1;
    o[0] = l.sum();
    o[1] = Box<int, 4>.size;
    Box<int, 3> b = Box<int, 3>(7);
    o[2] = pick(b);
    o[3] = l.N;
    FB f = FB(2);
    o[4] = f.get() + FB::size;
    o[5] = b.conv<int>(6);
    o[6] = b.own<9>();
    o[7] = b.conv(3);
}
""",
        [12, 8, 7, 3, 12, 6, 12, 3],
    ),
    "operators": (
        """RWStructuredBuffer<int> o;
struct S {
    int v;
};
S operator+(S a, S b) {
    S r = a;
    r.v += b.v;
    return r;
};
S operator-(S a) {
    S r;
    r.v = -a.v;
    return r;
};
S operator*(S a, int k) {
    S r;
    r.v = a.v * k;
    return r;
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    S a = {3};
    S b = {4};
    let c = a + b;
    o[0] = c.v;
    o[1] = (-a).v;
    o[2] = (a * 5 + b).v;
}
""",
        [7, 4294967293, 19],
    ),
    "optional_values": (
        """RWStructuredBuffer<int> o;
Optional<int> find(int a) {
    if (a > 3)
        return a * 2;
    return none;
};
[shader("compute")][numthreads(1, 1, 1)] void main() {
    Optional<int> i = none;
    o[0] = i.hasValue ? 1 : 2;
    let f = find(5);
    if (f.hasValue)
        o[1] = f.value;
    if (let x = find(6)) {
        o[2] = x;
    }
    o[3] = find(1) == none ? 9 : 8;
}
""",
        [2, 10, 12, 9],
    ),
    "tuples": (
        """RWStructuredBuffer<int> o;
;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    Tuple<int, float> t = makeTuple(3, 4.0);
    o[0] = t._0;
    o[1] = int(t._1);
}
""",
        [3, 4],
    ),
    "extensions": (
        """RWStructuredBuffer<int> o;
struct S {
    int v;
    int one() { return v + 1; }
};
extension S{int more(){return v * 10 + one();
}
static int z() { return 8; }
}
;
extension int{int sq(){return this * this;
}
}
;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    S s;
    s.v = 9;
    o[0] = s.more();
    o[1] = S.z();
    int k = 5;
    o[2] = k.sq();
}
""",
        [100, 8, 25],
    ),
    "interface_calls": (
        """RWStructuredBuffer<int> o;
interface IShape {
    float area();
    static int id();
};
struct Sq : IShape {
    float s;
    float area() { return s * s; }
    static int id() { return 1; }
};
struct Ci : IShape {
    float r;
    float area() { return 3.0 * r * r; }
    static int id() { return 2; }
};
float total<T : IShape>(T x) { return x.area() + T.id(); };
int g2<T>(T a) where T : IShape { return T.id(); };
[shader("compute")][numthreads(1, 1, 1)] void main() {
    Sq q = {3.0};
    Ci c = {2.0};
    o[0] = int(total(q));
    o[1] = int(total(c));
    o[2] = g2(q);
    o[3] = int(total<Ci>(c));
}
""",
        [10, 14, 1, 14],
    ),
    "flag_enumerations": (
        """RWStructuredBuffer<int> o;
[Flags] enum G { A, B, C = 5, D, E };
[Flags] enum H { N = 0, A, B };
[shader("compute")][numthreads(1, 1, 1)] void main() {
    o[0] = int(G.D);
    o[1] = int(G.E);
    o[2] = int(H.A);
    o[3] = int(H.B);
    o[4] = int(G.A);
}
""",
        [10, 20, 1, 2, 1],
    ),
    "atomic_types": (
        """RWStructuredBuffer<int> o;
RWStructuredBuffer<Atomic<int>> c;
groupshared Atomic<uint> gs;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    o[0] = c[0].add(3);
    o[1] = c[0].load();
    c[1].store(5);
    o[2] = c[1].exchange(6);
    o[3] = c[1].compareExchange(6, 9);
    c[2] += 4;
    o[4] = c[2].max(100);
    gs.store(2);
    gs.add(3);
    o[5] = int(gs.load());
    c[3]++;
    o[6] = c[4].increment();
    o[7] = c[5].and (6);
    c[6].sub(1);
}
""",
        [4, 7, 5, 6, 22, 5, 9, 16],
    ),
    "inferred_types": (
        """RWStructuredBuffer<int> o;
;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    let z = 3;
    var y = 4;
    y <<= 2;
    o[0] = y;
    let v = float3(1, 2, 3);
    o[1] = int(dot(v, v));
    var arr : int[3] = {1, 2, 3};
    o[2] = arr[1];
    int b[] = {4, 5, 6};
    o[3] = b[2];
    o[4] = b.getCount();
    let q : uint = 7;
    o[5] = int(q);
}
""",
        [16, 14, 2, 6, 3, 7],
    ),
    "writes_through_properties": (
        """RWStructuredBuffer<int> o;
struct In {
    int v;
    float3 dir;
    property int twice {
        get { return v * 2; }
        set(int given) { v = given / 2; }
    }
};
struct Out {
    In a;
    int log;
    property In inner {
        get { return a; }
        set {
            a = newValue;
            log += 1;
        }
    }
    property float3 heading {
        get { return a.dir; }
        set {
            a.dir = newValue;
            log += 10;
        }
    }
    __subscript(int i)->int{get{return a.v;
} set { a.v = newValue; }
}
[mutating] void run() {
    inner.v = 5;
    inner.twice += 4;
    heading.y = 3.0;
}
}
;
[shader("compute")][numthreads(1, 1, 1)] void main() {
    Out s;
    s.a.v = 1;
    s.a.dir = float3(1, 1, 1);
    s.log = 0;
    s.inner.twice = 8;
    o[0] = s.a.v;
    s.heading.x += 2.0;
    o[1] = int(s.a.dir.x);
    o[2] = s.log;
    s[0] = 6;
    s[1] += 1;
    o[3] = s[2];
    s.run();
    o[4] = s.a.v;
    o[5] = int(s.a.dir.y);
    o[6] = s.log;
}
""",
        [4, 3, 11, 7, 7, 3, 23],
    ),
}


@pytest.mark.parametrize("target", ["vulkan", "slang"])
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_objects_give_the_values_of_slangs_own_compiler(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    buffers = [
        [(7 * i + 3 * binding + 1) % 23 for i in range(64)] for binding in (0, 1)
    ]
    found = _results(
        tmp_path, target, source, ".slang", buffers[: 1 + ("c;" in source)]
    )
    assert found[0][: len(expected)] == expected


def _written(source):
    return generate_code(parse_code(tokenize_code(source)))


def test_a_reference_accessor_becomes_a_getter_and_a_setter():
    written = _written(
        """struct S { int a[4]; __subscript(int i) -> int { ref { return a[i]; } } }
void f(inout S s) { s[2] += 1; }"""
    )
    assert "s.set_at(2, s.get_at(2) + 1);" in written
    assert "a[i] = newValue;" in written


@pytest.mark.parametrize(
    "source, reason",
    [
        (
            "struct S { property int p { get { return 1; } } } void f(S s) { s.p = 2; }",
            "without a setter",
        ),
        (
            "struct S { __subscript(int i) -> int { get { return i; } set {} } } int n();"
            " void f(S s) { s[n()] += 2; }",
            "would run twice",
        ),
        (
            "groupshared Atomic<int> c; void f() { c.add(1, MemoryOrder.SeqCst); }",
            "a memory order other than MemoryOrder.Relaxed",
        ),
        (
            "groupshared Atomic<int> c; int f() { return c++; }",
            "an atomic update whose value is used at once",
        ),
        (
            "struct S { int a = 1; } void f() { S s = {1, 2}; }",
            "too many values",
        ),
        (
            "struct S { int v; } S operator++(S a) { return a; }",
            "operator '++' with a definition of its own",
        ),
    ],
)
def test_what_has_no_form_is_refused(source, reason):
    with pytest.raises(SlangImportRefused, match=re.escape(reason)):
        _written(source)
