"""Metal types named as C and C++ allow: with their keyword, and as a specialization that declares its own members."""

from __future__ import annotations

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tests.metal_compiler import compile_where_available

HEAD = "#include <metal_stdlib>\nusing namespace metal;\n"

# As in Random123, whose typedefs keep `struct`.
KEYWORDS = HEAD + """
typedef unsigned char uchar;
typedef unsigned uint;
using uint32_t = uint;
struct words { uint v[4]; };
typedef struct words counter;
enum Mode { FIRST = 1, LAST = 5 };
struct Holder { struct words inner; enum Mode mode; };
struct Later;
struct Later { uint a; };
using Own = struct words;
template <class T> struct Box { T v; };

struct words make(uint a);
struct words make(uint a) {
    struct words r = {{a, 2, 3, 4}};
    return r;
}
inline uint total(const thread struct words& a, enum Mode m) { return a.v[0] + a.v[3] + uint(m); }
inline counter next(counter in) {
    in.v[0] += 10;
    return in;
}

kernel void k(device uint* o [[buffer(0)]], const device struct words* in [[buffer(1)]],
              const device struct Holder& h [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    struct words words = make(i + 1);
    thread struct words* p = &words;
    p->v[0] += 1;
    counter c = next(*p);
    struct Later later = {100};
    struct Box<uint> box = {1000};
    Own own = {{0, 0, 7, 0}};
    o[3 * i] = total(words, LAST) + later.a + box.v;
    o[3 * i + 1] = in[i].v[1] + h.inner.v[2] + uint(h.mode) + sizeof(struct words);
    o[3 * i + 2] = c.v[0] + own.v[2];
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_types_named_with_their_keyword(tmp_path, target):
    holder = [0, 0, 40, 0, 5]
    buffers = [("I", [0] * 6), ("I", range(1, 9)), ("I", holder)]
    out = kernel_values(tmp_path, KEYWORDS, target, buffers, 2)[0]
    assert out == [
        *(2 + 4 + 5 + 1100, 2 + 40 + 5 + 16, 12 + 7),
        *(3 + 4 + 5 + 1100, 6 + 40 + 5 + 16, 13 + 7),
    ]


@pytest.mark.parametrize("target", ["metal", "cgl", "cuda", "opencl", "mojo"])
def test_the_keyword_is_left_out(tmp_path, target):
    path = tmp_path / "named.metal"
    path.write_text(KEYWORDS)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "metal":
        assert "struct words words" not in code
        compile_where_available(tmp_path, code)


SPECIALIZED = HEAD + """
template <typename T> struct Cell { T value; };
template <> struct Cell<int> { int value; int extra[2]; };
template <typename T, int N> struct Row { T cells[N]; };
template <> struct Row<float, 2> { float first; float second; float third; };
struct Both { Cell<int> whole; Cell<float> part; };

kernel void k(device float* o [[buffer(0)]], const device Both* in [[buffer(1)]],
              device Cell<int>* cells [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    Cell<int> a = {1, {2, 3}};
    Cell<float> b = {0.5};
    Row<float, 2> c = {10, 20, 30};
    Row<float, 1> d;
    d.cells[0] = 0.25;
    cells[i] = in[i].whole;
    cells[i].extra[1] += a.extra[1];
    o[2 * i] = a.value + a.extra[0] + b.value + c.third + d.cells[0];
    o[2 * i + 1] = in[i].whole.extra[1] * 100 + in[i].part.value + sizeof(Cell<int>) * 1000;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_specialized_structure_has_its_own_members(tmp_path, target):
    """``Cell<int>`` declared one member, as the template does, and ``extra`` was refused."""
    records = [0] * 8
    records[1:3], records[5:7] = [5, 6], [7, 8]
    buffers = [("f", [0.0] * 4), ("i", records), ("i", [0] * 6)]
    out, _, cells = kernel_values(tmp_path, SPECIALIZED, target, buffers, 2)
    assert out == [33.75, 12600.0, 33.75, 12800.0]
    assert cells == [0, 5, 9, 0, 7, 11]


def test_a_specialized_structure_in_metal(tmp_path):
    path = tmp_path / "cells.metal"
    path.write_text(SPECIALIZED)
    compile_where_available(
        tmp_path, crosstl.translate(str(path), backend="metal", format_output=False)
    )
