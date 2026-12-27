"""Slang declarations beyond those of HLSL: inheritance, generic constructors and subscripts, ``$for``, link-time constants.

The expected values are those the SPIR-V of Slang's own compiler gives.
"""

import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

FORMS = """enum Mode { Low = 1, High = 2 }
interface IFoo { int run(int x); }
interface INamed { int id(); }
struct A : IFoo { int k; int run(int x) { return x + k; } }
struct B : INamed { int id() { return 7; } }
struct Pair { int a; float b;
  __init(int v) { a = v; b = 0.5; }
  __init<T : IInteger, U : IFloat>(T x, U y) { a = x.toInt() * 2; b = y.toFloat(); }
  __subscript<T : IInteger>(T i) -> int { get { return a + i.toInt(); } set { a = newValue - i.toInt(); } }
  __subscript(int i, int j) -> int { get { return a * i + j; } } }
int scale<let M : Mode, let N : int>(int x) { if (M == Mode.High) return x * N; else if (N > 3) { static_assert(N > 3, "large"); return x - N; } return x; }
int use<T>(T t, int x) where optional T : IFoo where optional T : INamed { int s = 100; if (T is IFoo) { s += t.run(x); } if (T is INamed) s += t.id(); return s; }
func sum<T>(T a, T b) -> T where T : IArithmetic { return a + b; }
extern static const int K = 3;
export struct Main : IFoo = A;
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  int x = 5 + int(t.x); A a = { 4 }; B b;
  o[0] = scale<Mode.High, 6>(x); o[1] = scale<Mode::Low, 6>(x); o[2] = scale<Mode.Low, 2>(x);
  o[3] = use(a, x); o[4] = use(b, x); o[5] = sum(x, 2); o[6] = int(sum(1.5, 2.5));
  Pair p = Pair(3u, 2.25); o[7] = p.a; o[8] = int(p.b * 4); p[2u] = 9; o[9] = p[1]; o[10] = p[2, 3]; Pair q = Pair(6); o[11] = q.a;
  int d[K * 2]; $for(i in Range(0, 6)) { d[i] = i * K; } o[12] = d[K + 2];
  $for(i in Range(2)) o[13 + i] = d[i + 1]; A m = { 8 }; o[15] = m.run(1);
}
"""

INHERITANCE = """interface IShape { float area(); float twice() { return 2 * area(); } }
struct Base { float2 a; float b;  float sum() { return a.x + a.y + b; } [mutating] void bump(float k) { b += k; } static int st(int x) { return x + 5; }
  property float half { get { return b / 2; } set { b = newValue * 2; } } }
struct Mid : Base, IShape { float c; float area() { return sum() * c; } float own() { return b + this.b; } }
struct Leaf : Mid { float d; float all() { return area() + d + half; } }
float take(Base v) { return v.a.x * 10 + v.b; }
void change(inout Base v) { v.b = 40; v.a.y = 2; }
float shape<T : IShape>(T t) { return t.twice(); }
RWStructuredBuffer<float> o; RWStructuredBuffer<Leaf> l;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
  Leaf v; v.a = float2(1, 2); v.b = 3; v.c = 4; v.d = 5;
  o[0] = v.sum(); o[1] = v.area(); o[2] = take(v); change(v); o[3] = v.b + v.a.y; o[4] = v.own();
   v.half = 6; o[6] = v.b; v.bump(0.5); o[7] = v.b; o[8] = Leaf::st(1);
  l[0] = v; l[0].d += 1; o[9] = l[0].d; Mid m = { float2(1, 2), 3, 4 }; o[5] = shape(m); o[10] = m.area(); o[11] = m.c;
  IShape s = m; o[12] = s.twice(); o[13] = sizeof(Leaf); Base q = v; o[14] = q.b;
}
"""

TARGETS = ["vulkan", "wgsl", "opengl", "directx", "slang"]


@pytest.mark.parametrize("target", TARGETS)
def test_declaration_forms_match_slangc(tmp_path, target):
    words, *_ = _results(tmp_path, target, FORMS, ".slang", [[0] * 16])
    values = [word - (word >> 31 << 32) for word in words]
    assert values == [30, -1, 5, 109, 107, 7, 4, 6, 9, 8, 17, 6, 15, 3, 6, 9]


def test_each_generic_copy_folds_its_own_else_if(tmp_path):
    # The first condition stays dynamic. Each else-if needs its own temporary statement list.
    path = tmp_path / "copies.slang"
    calls = "\n".join(f"o[{n}] = scale<{n}>(int(t.x));" for n in range(33))
    path.write_text("""int scale<let N : int>(int x) {
    if (x > 0) return x * N;
    else if (N > 31) { static_assert(N > 31, "large"); return x - N; }
    return x;
}
RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1,1,1)] void main(uint3 t : SV_DispatchThreadID) {
""" + calls + "\n}")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert code.count("static_assert(") == 1
    assert 'static_assert(32 > 31, "large");' in code


@pytest.mark.parametrize("target", TARGETS)
def test_inheritance_matches_slangc(tmp_path, target):
    words, *_ = _results(tmp_path, target, INHERITANCE, ".slang", [[0] * 16, [0] * 16])
    values = struct.unpack("<16f", struct.pack("<16I", *words))
    assert values[:15] == (
        6.0,
        24.0,
        13.0,
        42.0,
        80.0,
        48.0,
        12.0,
        12.5,
        6.0,
        6.0,
        24.0,
        4.0,
        48.0,
        20.0,
        12.5,
    )


@pytest.mark.parametrize(
    "declarations, reason",
    [
        ("struct A { int a; } struct B { int b; } struct C : A, B { int c; }", "bases"),
        ("extern static const int N;", "link-time constant"),
    ],
)
def test_forms_without_a_translation_are_refused(tmp_path, declarations, reason):
    source = tmp_path / "forms.slang"
    source.write_text(declarations + "\nfloat f(float x) { return x; }\n")
    with pytest.raises(SlangImportRefused, match=reason):
        crosstl.translate(str(source), backend="cgl")
