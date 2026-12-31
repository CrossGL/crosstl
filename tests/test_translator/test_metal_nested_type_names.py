"""Types that a Metal structure declares or names for itself: ``Outer::Inner``, ``Outer::Alias`` and their members."""

import pytest

from tests.kernel_value_helpers import kernel_values

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")
SOURCE = """
#include <metal_stdlib>
using namespace metal;
struct Grid {
    struct Cell {
        float v;
        enum Kind { First = 3, Second };
        float twice() const { return v * 2; }
    };
    using T = Cell;
    using U = T;
    typedef Cell W;
    using Point = float2;
    using Place = Point;
    Cell cells[2];
    Place place;
    T make(float x) const { T t; t.v = x + place.x; return t; }
};
template <typename V> struct Box {
    struct Item { V v; };
    using Entry = Item;
    Entry entry;
};
float by_name(Grid::Cell cell) { return cell.twice(); }
float by_alias(Grid::T cell) { return cell.twice() + 1; }
Grid::U changed(Grid::W cell) { cell.v += 1; return cell; }

kernel void names(device float* out [[buffer(0)]], const device float* in [[buffer(1)]]) {
    Grid g;
    g.cells[0].v = in[0];
    g.cells[1].v = in[1];
    g.place = float2(in[0], in[1]);
    BODY
}
"""
CASES = {
    "aliases": (
        "Grid::T t = g.cells[1]; Grid::U u = g.cells[0]; Grid::W w = u; out[0] = t.v + u.v + w.v;",
        [4],
    ),
    "vectors": (
        "Grid::Place r = Grid::Point(1, 2); g.place = r + r; out[0] = r.y + g.place.y;",
        [6],
    ),
    "enumerators": (
        "g.cells[0].v = Grid::Cell::Second; out[0] = g.cells[0].v + Grid::Cell::Kind::First;",
        [7],
    ),
    "templates": (
        "Box<float> b; b.entry.v = in[1]; Box<float>::Entry e = b.entry; Box<float>::Item i = e; "
        "using B = Box<int>; B n; n.entry.v = 5; B::Entry m = n.entry; B::Item k = m; "
        "out[0] = e.v + i.v + n.entry.v; out[1] = k.v + m.v;",
        [9, 10],
    ),
    "results": ("Grid::T t = g.make(3); out[0] = t.twice();", [8]),
    "functions": (
        "Grid::Cell c{in[1]}; Grid::T t{3}; out[0] = by_name(c) + by_alias(t); out[1] = by_alias(c); "
        "out[2] = changed(t).v; out[3] = Grid::Cell{4}.twice();",
        [11, 5, 4, 8],
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", sorted(CASES))
def test_names_of_nested_types(tmp_path, target, case):
    body, wanted = CASES[case]
    buffers = [("f", [0.0] * 4), ("f", [1.0, 2.0])]
    source = SOURCE.replace("BODY", body)
    found = kernel_values(tmp_path, source, target, buffers, 1)[0]
    assert found[: len(wanted)] == wanted
