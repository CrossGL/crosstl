"""Slang generics over any number of types or values, ``each T``, and the ``expand`` that repeats code for them.

The expected values are those the SPIR-V of Slang's own compiler gives.
"""

import struct

import pytest

import crosstl
from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_translator.test_memory_views import _results

PROGRAM = """interface IVal { float get(float s); }
struct A : IVal { float a; float get(float s) { return a * s; } }
struct B : IVal { float2 b; float get(float s) { return b.x + b.y * s; } }
RWStructuredBuffer<float> o;
void add(inout float s, float v) { s = s * 2 + v; }
float total<each T : IVal>(float scale, float last, expand each T vs) { float s = 0; expand add(s, (each vs).get(scale)); return s + last; }
float weighted<let N : int, each T : IVal>(float w[N], expand each T vs) { float s = N; int i = 0; expand s += (each vs).get(w[i++]); return s; }
struct Sum<each T : IVal> { Tuple<expand each T> parts; float run(float k) { float s = countof(T); expand s += (each parts).get(k); return s; } }
struct Poly<let each C : int> { float eval(float x) { float r = 0; expand r = r * x + each C; return r; } static const int N = countof(C); }
float outer<each T : IVal>(expand each T vs) { return total(2.0, 0.5, expand each vs) + total(1.0, 1.5, expand each vs); }
float two<each T : IFloat, each U : IInteger>(Tuple<expand each T> t, Tuple<expand each U> u) { float s = countof(T) * 10 + countof(U); expand s += (each t).toFloat(); expand s -= (each u).toInt(); return s; }
[shader("compute")][numthreads(1,1,1)] void main() {
  A a = { 3 }; B b = { float2(1, 2) };
  o[0] = total(2.0, 1.0, a, b); o[1] = total(3.0, 7.0); o[2] = total<A>(1.0, 0.25, a);
  float w[2] = { 5, 6 }; o[3] = weighted(w, a, b); o[4] = weighted(w, b);
  Sum<A, B, A> s; s.parts = makeTuple(a, b, a); o[5] = s.run(2);
  Poly<1, -2, 3> p; o[6] = p.eval(4); o[7] = Poly<1, -2, 3>::N;
  o[8] = outer(b, a, b); o[9] = two(makeTuple(1.5, 2.5), makeTuple(3u));

}
"""

VALUES = [18.0, 7.0, 3.25, 30.0, 13.0, 20.0, 11.0, 3.0, 60.0, 22.0]


@pytest.mark.parametrize("target", ["spirv", "wgsl", "opengl", "directx", "slang"])
def test_packs_match_slangc(tmp_path, target):
    words, *_ = _results(tmp_path, target, PROGRAM, ".slang", [[0] * 16])
    values = struct.unpack(f"<{len(words)}f", struct.pack(f"<{len(words)}I", *words))
    assert list(values[: len(VALUES)]) == VALUES


ENTRY = """RWStructuredBuffer<int> o;
[shader("compute")][numthreads(1, 1, 1)] void main() { BODY }
"""


def _crossgl(tmp_path, declarations, body):
    source = tmp_path / "packs.slang"
    source.write_text(declarations + ENTRY.replace("BODY", body))
    return crosstl.translate(str(source), backend="cgl")


@pytest.mark.parametrize(
    "text, expected",
    [
        ("countof(D)", "o[0] = n_10_20_30();"),
        ("__first(D)", "return 10;"),
        ("__last(D)", "return 30;"),
        ("countof(__trimFirst(__trimLast(D)))", "return 1;"),
    ],
)
def test_functions_of_a_pack(tmp_path, text, expected):
    text = _crossgl(
        tmp_path,
        f"int n<let each D : int>() where nonempty(D) {{ return {text}; }}\n",
        "o[0] = n<10, 20, 30>();",
    )
    assert expected in text


def test_shape_packs(tmp_path):
    text = _crossgl(
        tmp_path,
        """struct Tile<let each D : int> {
    Tile<__shapePermute(D, Order)> permute<let each Order : int>() { Tile<__shapePermute(D, Order)> r; return r; }
}
Tile<__shapeConcat(A, B, Axis)> cat<let Axis : int, let each A : int, let each B : int>(Tile<A> l, Tile<B> r) {
    Tile<__shapeConcat(A, B, Axis)> t; return t;
}
int size<let each D : int>(Tile<D> t) { int s = 0; expand s = s * 100 + each D; return s; }
""",
        "Tile<16, 32> a; o[0] = size(cat<1>(a, a)); o[1] = size(a.permute<1, 0>());",
    )
    assert "Tile_16_64" in text and "Tile_32_16" in text


def test_packs_of_different_lengths_are_refused(tmp_path):
    with pytest.raises(SlangImportRefused, match="different lengths"):
        _crossgl(
            tmp_path,
            "int f<each T, each U>(Tuple<expand each T> t, Tuple<expand each U> u) "
            "{ int s = 0; expand s += (each t) * (each u); return s; }\n",
            "o[0] = f(makeTuple(1, 2), makeTuple(3));",
        )


CONCAT = """RWStructuredBuffer<int> o;
struct Tuple2<T,U> { U wrong; T extra; };
int crossgl_concat(int x) { return x + 1; }
Tuple<int, float> pair(inout int n) {
    n += 1;
    return makeTuple(n, 2.5);
}
[shader("compute")][numthreads(1,1,1)]
void main() {
    int n = 3;
    let a = concat(pair(n), makeTuple(7u, -2));
    let b = concat(makeTuple(), concat(makeTuple(11), makeTuple(13)));
    let c = concat(a, b);
    let d = concat(makeTuple(17), makeTuple(8));
    o[0] = c._0;
    o[1] = int(c._1 * 4.0);
    o[2] = int(c._2);
    o[3] = c._3;
    o[4] = n;
    o[5] = c._4;
    o[6] = c._5;
    o[7] = d._0;
    o[8] = crossgl_concat(d._1);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "opengl", "directx", "slang"])
def test_concat_preserves_members_and_evaluates_each_input_once(tmp_path, target):
    guard = [0xDEADBEEF] * 7
    (words,) = _results(tmp_path, target, CONCAT, ".slang", [[0] * 9 + guard])
    # pair runs once, yielding (4, 2.5), and the user's crossgl_concat still adds one.
    assert words == [4, 10, 7, 0xFFFFFFFE, 4, 11, 13, 17, 9, *guard]


def test_concat_reuses_the_helper_for_each_concrete_tuple_pair(tmp_path):
    text = _crossgl(
        tmp_path,
        "",
        "let a = concat(makeTuple(2), makeTuple(3)); "
        "let b = concat(makeTuple(5), makeTuple(7)); o[0] = a._1 + b._0;",
    )
    assert text.count("Tuple2_int_int crossgl_concat(") == 1
    assert text.count("crossgl_concat(") == 3
    assert "return Tuple2_int_int(left._0, right._0);" in text


def test_concat_declared_by_the_user_keeps_its_own_result(tmp_path):
    text = _crossgl(
        tmp_path,
        "int concat(Tuple<int> lhs, Tuple<int> rhs) {return lhs._0 - rhs._0;}",
        "o[0] = concat(makeTuple(9), makeTuple(6));",
    )
    assert "crossgl_concat" not in text
    assert "o[0] = concat(Tuple1_int(9), Tuple1_int(6));" in text
