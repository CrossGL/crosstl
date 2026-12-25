"""Slang values of an interface type, whose methods are chosen while the shader runs.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SHAPES = """interface IBase { float area(); }
interface IShape : IBase { int id(int k); [mutating] void grow(float f); property float size { get; set; } }
struct Circle : IShape {
    float r;
    int id(int k) { return 10 + k; }
    float area() { return r * r * 3; }
    [mutating] void grow(float f) { r += f; }
    property float size { get { return r; } set { r = newValue; } }
}
struct Box : IShape {
    float2 e;
    int id(int k) { return 20 + k; }
    float area() { return e.x * e.y; }
    [mutating] void grow(float f) { e *= f; }
    property float size { get { return e.x; } set { e = newValue; } }
}
IShape pick(int k) {
    if (k == 0) { Circle c; c.r = 2; return c; }
    Box b = { float2(3, 5) };
    return b;
}
"""

PROGRAM = SHAPES + """RWStructuredBuffer<float> o;
float total(IBase s) { return s.area(); }
float both<T : IShape>(T t) { return t.area() + t.id(1); }
struct Holder { IShape s; int n; }
[shader("compute")][numthreads(1, 1, 1)] void main() {
    for (int i = 0; i < 2; i++) {
        IShape s = pick(i);
        o[i * 10] = s.area(); o[i * 10 + 1] = s.id(3); s.grow(2); o[i * 10 + 2] = s.area();
        s.size = 7; o[i * 10 + 3] = s.size; o[i * 10 + 4] = s is Box ? 1 : 0;
        o[i * 10 + 5] = total(s); o[i * 10 + 6] = both(s);
        if (let b = s as Box) { o[i * 10 + 7] = b.e.y; }
    }
    Circle c; c.r = 1; o[20] = total(c);
    IShape a[2]; a[0] = c; a[1] = pick(1); o[21] = a[int(o[30])].area() + a[1].area();
    Holder h; h.s = c; h.n = 4; IShape t = h.s; t.grow(1); o[22] = t.area() + h.s.area(); o[23] = both(c);
}
"""
EXPECTED = {
    0: [12, 13, 48, 7, 0, 147, 158, 0],
    10: [15, 23, 60, 7, 1, 49, 70, 7],
    20: [3, 18, 15, 14],
}


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_methods_are_those_of_the_value_held(tmp_path, target):
    found = _results(tmp_path, target, PROGRAM, ".slang", [[0] * 32])[0]
    values = struct.unpack(
        "<32f", struct.pack("<32I", *(v & 0xFFFFFFFF for v in found))
    )
    for start, expected in EXPECTED.items():
        assert list(values[start : start + len(expected)]) == expected


GENERIC = """interface IVal<T> { T get(T x); T twice(T x) { return get(get(x)); } }
interface IBoth : IVal<float> { int id(); }
struct A : IBoth { float a; float get(float x) { return a * x; } int id() { return 7; } }
struct B : IBoth { float b; float get(float x) { return b + x; } int id() { return 9; } }
struct M<T : IFloat> : IVal<T> { T k; T get(T x) { return k * x + k; } }
struct V : IVal<float3> { float3 k; float3 get(float3 x) { return k * x; } }
struct S<int N> : IBoth { float get(float x) { return x + N; } int id() { return N; } }
RWStructuredBuffer<float> o;
IVal<float> make(uint k) { if (k == 0) { A a; a.a = 3; return a; } if (k == 1) { M<float> m; m.k = 4; return m; } B b; b.b = 5; return b; }
float use<T : IVal<float>>(T v) { return v.get(10); }
float run(IVal<float3> v) { return v.get(float3(1, 2, 3)).z; }
[shader("compute")][numthreads(1,1,1)] void main(uint3 id : SV_DispatchThreadID) {
  for (uint i = 0; i < 3; i++) { IVal<float> v = make(i + id.x); o[i] = v.get(2); o[3 + i] = v.twice(3); }
  V v; v.k = float3(4, 5, 6); o[6] = run(v); IBoth q = S<5>(); o[7] = q.id() + q.get(1); A a; a.a = 2; q = a; o[8] = q.id() + q.get(1); o[9] = use(a);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_values_of_generic_interfaces_and_structures(tmp_path, target):
    found = _results(tmp_path, target, GENERIC, ".slang", [[0] * 16])[0]
    values = struct.unpack("<10f", struct.pack("<10I", *found[:10]))
    assert list(values) == [6, 12, 7, 27, 68, 13, 18, 11, 9, 20]


REFUSED = {
    "a_buffer": (
        SHAPES
        + "StructuredBuffer<IShape> s; RWStructuredBuffer<float> o;"
        + '[shader("compute")][numthreads(1, 1, 1)] void main() { o[0] = s[0].area(); }',
        "the resource 's' with a value of an interface type",
    ),
    "no_conforming_structure": (
        "interface ILight { float power(); } RWStructuredBuffer<float> o;"
        "float use(ILight l) { return l.power(); }"
        '[shader("compute")][numthreads(1, 1, 1)] void main() { o[0] = 1; }',
        "a value of the interface 'ILight', to which no structure",
    ),
    "a_structure_that_does_not_conform": (
        SHAPES
        + "struct Other { int x; } RWStructuredBuffer<float> o;"
        + '[shader("compute")][numthreads(1, 1, 1)] void main() { Other x; IShape s = x; o[0] = s.area(); }',
        "a value of the type 'Other' for the interface 'IShape'",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_has_no_tagged_structure_is_refused(tmp_path, name):
    source, reason = REFUSED[name]
    path = tmp_path / "program.slang"
    path.write_text(source)
    with pytest.raises(Exception) as caught:
        crosstl.translate(str(path), backend="vulkan", format_output=False)
    assert reason in str(caught.value)
