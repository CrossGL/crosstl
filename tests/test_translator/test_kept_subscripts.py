"""Subscripts with side effects of places that an output reads or stores in several steps."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics import kept_subscripts
from tests.kernel_value_helpers import kernel_values

TARGETS = ["directx", "slang", "metal", "opengl", "vulkan", "wgsl"]
BLOCK = """#version 450
layout(local_size_x = 1) in;
struct Item { vec2 place; int n; float weight; };
layout(std430, binding = 0) buffer Block {
    uint count; uint calls; uint o[4];
    Item items[2]; mat2 turns[2]; float sizes[3]; bvec2 flags[2];
};
uint calls_so_far = 0;
uint next() { return calls_so_far++; }
void grow(inout Item item) { item.n += 1; item.weight = 9.0; }
void main() { %s calls = calls_so_far; }
"""


def _bits(*numbers):
    return [struct.unpack("I", struct.pack("f", number))[0] for number in numbers]


def _words(**changed):
    """The words of ``Block``, with the members ``changed``."""
    members = {
        "count": [0],
        "calls": [0],
        "o": [0, 0, 0, 0],
        "items": [*_bits(1, 2), 3, *_bits(4), *_bits(5, 6), 7, *_bits(8)],
        "turns": _bits(*range(1, 9)),
        "sizes": _bits(1, 2, 3),
        "padding": [0],
        "flags": [1, 0, 0, 1],
    }
    members.update(changed)
    return [word for words in members.values() for word in words]


def _run(tmp_path, source, target, suffix, buffers):
    """The buffers that ``source`` leaves. Metal output is read back, because no Metal device runs here."""
    options = {}
    if target == "metal":
        path = tmp_path / f"source{suffix}"
        path.write_text(source)
        source = crosstl.translate(str(path), backend="metal", format_output=False)
        target, suffix = "vulkan", ".metal"
    if suffix == ".metal":
        options = {"source_options": {"threadgroup_size": [1, 1, 1]}}
    layout = target == "directx"
    return kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix, dx_layout=layout, **options
    )


ITEM = [*_bits(1, 2), 3, *_bits(4)]
OTHER = [*_bits(5, 6), 7, *_bits(8)]
STATEMENTS = {
    # The usual way to append to a buffer.
    "append": (
        "items[atomicAdd(count, 1u)] = Item(vec2(9.0), 5, 6.0);",
        {"count": [1], "items": [*_bits(9, 9), 5, *_bits(6), *OTHER]},
    ),
    "load": (
        "Item i = items[next()]; o[0] = uint(i.n);",
        {"calls": [1], "o": [3, 0, 0, 0]},
    ),
    "matrix": (
        "turns[next()] = mat2(9.0, 8.0, 7.0, 6.0);",
        {"calls": [1], "turns": _bits(9, 8, 7, 6, 5, 6, 7, 8)},
    ),
    "matrix-element": (
        "o[0] = uint(turns[next()][1].x);",
        {"calls": [1], "o": [3, 0, 0, 0]},
    ),
    "compound": ("sizes[next()] += 4.0;", {"calls": [1], "sizes": _bits(5, 2, 3)}),
    "step": (
        "o[0] = uint(items[next()].n++);",
        {
            "calls": [1],
            "o": [3, 0, 0, 0],
            "items": [*_bits(1, 2), 4, *_bits(4), *OTHER],
        },
    ),
    "swizzle": (
        "items[next()].place.yx = vec2(8.0, 9.0);",
        {"calls": [1], "items": [*_bits(9, 8), 3, *_bits(4), *OTHER]},
    ),
    "assigned-value": (
        "o[0] = (sizes[next()] = 4.0) > 1.0 ? 5 : 6;",
        {"calls": [1], "o": [5, 0, 0, 0], "sizes": _bits(4, 2, 3)},
    ),
    "argument": (
        "grow(items[next()]);",
        {"calls": [1], "items": [*_bits(1, 2), 4, *_bits(9), *OTHER]},
    ),
    "second-operand": (
        "if (count > 0 && turns[next()][0].x < 9.0) o[0] = 1;"
        "if (count == 0 && turns[next()][0].x < 9.0) o[1] = 1;",
        {"calls": [1], "o": [0, 1, 0, 0]},
    ),
    "branch": (
        "Item i = count == 0 ? items[next()] : items[1]; o[0] = uint(i.n);",
        {"calls": [1], "o": [3, 0, 0, 0]},
    ),
    "loop": (
        "for (int i = 0; i < 2; items[next()].n += 2) i++;",
        {
            "calls": [2],
            "items": [*_bits(1, 2), 5, *_bits(4), *_bits(5, 6), 9, *_bits(8)],
        },
    ),
    "two-subscripts": (
        "turns[next()][next()].yx = vec2(8.0, 9.0);",
        {"calls": [2], "turns": _bits(1, 2, 9, 8, 5, 6, 7, 8)},
    ),
    "copy": (
        # GLSL chooses the target first.
        "items[next()] = items[next()];",
        {"calls": [2], "items": [*OTHER, *OTHER]},
    ),
    "old-value-after-the-new-one": (
        # GLSL reads the old value after it evaluated the operand.
        "items[next()].n += (items[0].n = 5);",
        {"calls": [1], "items": [*_bits(1, 2), 10, *_bits(4), *OTHER]},
    ),
    "element-after-its-subscript": (
        "o[0] = uint(sizes[int(sizes[2] = 2.0)]);",
        {"o": [2, 0, 0, 0], "sizes": _bits(1, 2, 2)},
    ),
    "component-of-booleans": (
        "flags[next()].y = true; flags[1].xy = flags[0].yx;",
        {"calls": [1], "flags": [1, 1, 1, 1]},
    ),
}


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("form", STATEMENTS)
def test_a_subscript_of_a_block_element_runs_once(tmp_path, target, form):
    statement, changed = STATEMENTS[form]
    (words,) = _run(tmp_path, BLOCK % statement, target, ".comp", [("I", _words())])
    assert words == _words(**changed)


ARRAYS = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Block { int o[6]; };
%s int a[2][2];
int calls = 0;
int next() { return calls++; }
void main() {
    %s
    for (int i = 0; i < 4; i++) a[i / 2][i %% 2] = i;
    a[next()] = int[2](5, 6);
    o[4] = a[next()][0]++;
    for (int i = 0; i < 4; i++) o[i] = a[i / 2][i %% 2];
    o[5] = calls;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("memory", [("shared", ""), ("const", "int a[2][2];")])
def test_a_subscript_of_an_array_runs_once(tmp_path, target, memory):
    source = ARRAYS % memory
    if memory[1]:
        source = source.replace("const int a[2][2];\n", "")
    (words,) = _run(tmp_path, source, target, ".comp", [("i", [0] * 6)])
    assert words == [5, 6, 3, 3, 2, 2]


HLSL = """
struct Item { float2 place; int n; };
RWStructuredBuffer<uint> o : register(u0);
RWStructuredBuffer<Item> items : register(u1);
static uint calls = 0;
uint next() { return calls++; }
[numthreads(1, 1, 1)]
void main() {
    uint at = (items[next()].n = 9) + 1;
    o[0] = at;
    items[next()].place *= 2.0;
    o[1] = calls;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_structured_buffers_of_hlsl(tmp_path, target):
    items = [*_bits(1, 2), 3, *_bits(4, 5), 6]
    buffers = [("I", [0, 0]), ("I", items)]
    result = _run(tmp_path, HLSL, target, ".hlsl", buffers)
    assert result == [[10, 2], [*_bits(1, 2), 9, *_bits(8, 10), 6]]


METAL = """#include <metal_stdlib>
using namespace metal;
struct Item { packed_float3 place; short n[2]; };
uint next(thread uint& calls) { return calls++; }
kernel void run(device int* o [[buffer(0)]], device Item* items [[buffer(1)]]) {
    uint calls = 0;
    Item item = items[next(calls)];
    o[0] = int(item.place[2]) + item.n[1];
    // clang evaluates the value first.
    o[calls] = int(next(calls)) + 5;
    o[next(calls) - 2] = o[next(calls)];
}
"""


@pytest.mark.parametrize("target", [name for name in TARGETS if name != "metal"])
def test_metal_loads_and_stores(tmp_path, target):
    items = [*_bits(1, 2, 3), 0x00040000]
    buffers = [("i", [0, 0, 7, 8]), ("I", items)]
    options = {"threadgroup_size": [1, 1, 1]}
    result = kernel_values(
        tmp_path,
        METAL,
        target,
        buffers,
        1,
        source_options=options,
        narrow_buffer_layout="source",
        dx_layout=target == "directx",
    )
    assert result[0] == [7, 6, 6, 8]


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_a_subscript_that_stays_repeated_is_refused(tmp_path, target, monkeypatch):
    monkeypatch.setattr(kept_subscripts.ValueStepSplitter, "run", lambda splitter: 0)
    path = tmp_path / "block.comp"
    path.write_text(BLOCK % "Item i = items[next()]; o[0] = uint(i.n);")
    with pytest.raises(
        kept_subscripts.RepeatedSubscriptError, match="has side effects"
    ):
        crosstl.translate(str(path), backend=target, format_output=False)
