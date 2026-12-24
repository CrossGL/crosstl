"""Slang's implicit conversions, bit casts, empty structures and constrained extensions.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main() '

PROGRAMS = {
    "reference_arguments": (
        """RWStructuredBuffer<int> o;
void next(inout int v) { v -= 9; } void put(out uint k, float x) { k = uint(x) + 1; }
int both(inout uint a, inout int b) { a += 2; b -= 3; return int(a) * b; }
"""
        + MAIN
        + """{ uint c = 20; next(c); o[0] = int(c); int k; put(k, 4.5); o[1] = k; int r = both(k, c); o[2] = r;
    o[3] = int(c) + k; next(o[4]); if (c > 2) { next(c); } o[5] = int(c); }""",
        [11, 5, 56, 15, -9, -1],
        ("vulkan", "slang", "wgsl"),
    ),
    "wide_and_narrow_bit_casts": (
        "RWStructuredBuffer<uint> o;" + MAIN + """{
    double d = double(o[0]) + 0.5; uint64_t l = bit_cast<uint64_t>(d); int64_t s = bit_cast<int64_t>(d);
    o[1] = uint(l >> 32); o[2] = uint(bit_cast<double>(l) + bit_cast<double>(s));
    half h = half(-2.5); uint16_t k = bit_cast<uint16_t>(h); int16_t n = bit_cast<int16_t>(h);
    o[3] = uint(k); o[4] = uint(int(n)); o[5] = asuint(float(bit_cast<half>(k)));
    o[6] = asuint(float(bit_cast<half>(n)));
}""",
        [0, 0x3FE00000, 1, 0xC100, 0xC100 - 0x10000, *[0xC0200000 - (1 << 32)] * 2],
        ("vulkan", "slang"),
    ),
    "empty_structures": (
        """struct Empty { int f() { return 3; } }; struct H { Empty e; int x; };
RWStructuredBuffer<int> o; int use(Empty e, int k) { return k + e.f(); }
"""
        + MAIN
        + "{ Empty e; o[0] = use(e, 1); o[1] = use(Empty(), 4); H h; h.x = 3; h.e = e; o[2] = h.x + h.e.f(); }",
        [4, 7, 6],
        ("vulkan", "slang", "wgsl"),
    ),
    "constrained_extensions": (
        """struct Pair<T> { T a; T b; };
extension<T : __BuiltinIntegerType> Pair<T> { T both() { return a & b; } }
extension<T : __BuiltinFloatingPointType> Pair<T> { T middle() { return (a + b) / T(2); } }
RWStructuredBuffer<int> o;
"""
        + MAIN
        + "{ Pair<int> p = { 6, 3 }; Pair<float> q = { 6, 3 }; o[0] = p.both(); o[1] = int(q.middle() * 10); }",
        [2, 45],
        ("vulkan", "slang", "wgsl"),
    ),
    "select_of_two_types": (
        "RWStructuredBuffer<int> o;"
        + MAIN
        + "{ bool c = o[9] == 0; o[0] = int(select(c, 1, 2.5) * 2); o[1] = int(select(!c, 1, 2.5) * 2); }",
        [2, 5],
        ("vulkan", "slang", "wgsl"),
    ),
    "types_of_a_structure": (
        """interface IBar { int bar(); }
interface IMaker { associatedtype Made : IBar; Made make(int x); This twice(); int both(int x) { Made m = make(x); return m.bar() + 1; } }
struct Impl : IBar { int v; int bar() { return v; } }
struct Holder : IMaker { typedef Impl Made; int k; Made make(int x) { Made b; b.v = x + k; return b; } This twice() { This r; r.k = k * 2; return r; } }
struct Other : IMaker { struct Made : IBar { int a; int b; int bar() { return a * b; } }; Made make(int x) { Made m = { x, 3 }; return m; } This twice() { return this; } }
struct List<T, let N : int> { typealias Element = T; typealias Row = Element[2]; Element items[N]; Element at(int i) { Element e = items[i]; return e; } This same() { This c = this; return c; } }
struct Tree { struct Node { int d; int twice() { return d * 2; } }; enum Kind { Leaf = 3, Inner }; Node n; Kind k; Node get() { return n; } }
int use<T : IMaker>(T t, int x) { T.Made m = t.make(x); return m.bar(); }
Tree.Node node(int v) { Tree.Node n; n.d = v; return n; }
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1, 1, 1)] void main() {
  Holder h; h.k = 5; Other q; o[0] = use(h, 2); o[1] = use(q, 4); o[2] = h.twice().k; o[3] = h.both(1); o[4] = q.both(2);
  List<int, 3> l = { 4, 5, 6 }; o[5] = l.at(1); List<int, 3>.Element e = l.same().items[2]; o[6] = e;
  Tree t; t.n = node(9); t.k = Tree.Kind.Inner; o[7] = t.get().twice(); o[8] = int(t.k); Tree::Node z = { 8 }; o[9] = z.d; Holder.Made w; w.v = 3; o[10] = w.bar(); }""",
        [7, 12, 10, 7, 7, 5, 6, 18, 4, 8, 3],
        ("vulkan", "slang", "wgsl"),
    ),
    "call_operators_and_converted_optionals": (
        """interface IFoo<T> { T zero(); T twice() { return zero(); } }
struct S : IFoo<int> { int zero() { return 4; } }
struct Mul { float base; float operator () () { return base; } float operator()(float x) { return base * x; } float operator()(float x, float y) { return base * x * y; } }
RWStructuredBuffer<int> o;
int use<U : IFoo<int>>(U u) { return u.twice(); }
Optional<float> widen(Optional<int> v) { return v; }
[shader("compute")][numthreads(1, 1, 1)] void main() { S s; o[0] = use(s); Mul m = { 2.5 }; o[1] = int(m() * 2); o[2] = int(m(3)); o[3] = int(m(3, 4)); Optional<int> v = o[4] + 7; Optional<float> w = widen(v); o[5] = w.hasValue ? int(w.value * 1.5) : -1; Optional<int> n = none; Optional<float> q = n; o[6] = q.hasValue ? 1 : 0; }""",
        [4, 5, 7, 30, 0, 10, 0],
        ("vulkan", "slang", "wgsl"),
    ),
    "an_extension_of_one_copy_and_a_checked_argument": (
        """interface ICase<int N> { static int apply(int v[N]); }
struct Case<int N> { }
extension Case<1> : ICase<1> { static int apply(int v[1]) { return v[0]; } }
extension Case<2> : ICase<2> { static int apply(int v[2]) { return v[0] - v[1]; } }
int chosen<int N>(int v[N]) where Case<N> : ICase<N> { return Case<N>.apply(v); }
int sum<int N>(int v[N]) {
    static_assert(N >= 1 && N <= 3, "one to three values");
    int s = 0; for (int i = 0; i < N; ++i) s += v[i]; return s;
}
RWStructuredBuffer<int> o;
"""
        + MAIN
        + "{ int a[2] = { 7, 2 }; int b[1] = { 4 }; o[0] = chosen<2>(a); o[1] = chosen<1>(b); o[2] = sum<2>(a); }",
        [5, 4, 9],
        ("vulkan", "slang", "wgsl"),
    ),
    "number_methods_and_named_case_labels": (
        """RWStructuredBuffer<int> o; static const int LOW = 7; static const int HIGH = LOW * 6;
struct S { static const int Q = 9; };
int g<T : IInteger, U : IFloat>(T a, U b) { return a.toInt() + int(b.toFloat() * 4); }
"""
        + MAIN
        + """{ o[0] = g(13, 3.5f); o[1] = int(g(uint(5), 2.25f)); switch (o[2] + 7) {
    case LOW: o[3] = 1; break; case HIGH: o[3] = 2; break; case S::Q: o[3] = 4; break; default: o[3] = 3; } }""",
        [27, 14, 0, 1],
        ("vulkan", "slang", "wgsl"),
    ),
}


def _signed(value):
    return value - (1 << 32) if value >= 1 << 31 else value


@pytest.mark.parametrize(
    ("name", "target"),
    [(name, target) for name, program in PROGRAMS.items() for target in program[2]],
)
def test_programs_give_slangs_values(tmp_path, name, target):
    source, expected, _ = PROGRAMS[name]
    found = _results(tmp_path, target, source, ".slang", [[0] * 64])
    assert [_signed(value) for value in found[0][: len(expected)]] == expected


@pytest.mark.parametrize("target", ["opengl", "metal"])
def test_a_reference_argument_of_another_type_goes_through_a_variable(tmp_path, target):
    path = tmp_path / "program.slang"
    path.write_text(PROGRAMS["reference_arguments"][0])
    written = crosstl.translate(str(path), backend=target, format_output=False)
    assert "int next_v = int(c);" in written
    assert "c = uint(next_v);" in written


def test_vectors_of_small_integers_have_crossgl_names(tmp_path):
    path = tmp_path / "program.slang"
    path.write_text(
        "StructuredBuffer<vector<int16_t, 2>> a; StructuredBuffer<uint8_t4> b; RWStructuredBuffer<int> o;"
        + MAIN
        + "{ vector<int8_t, 3> v = vector<int8_t, 3>(1, 2, 3); o[0] = a[0].y + b[0].z + v.z; }"
    )
    written = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "StructuredBuffer<i16vec2> a" in written
    assert "StructuredBuffer<u8vec4> b" in written
    assert "i8vec3 v" in written
