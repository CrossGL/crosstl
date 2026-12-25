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
