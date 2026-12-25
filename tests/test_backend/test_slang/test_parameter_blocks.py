"""Slang structures that hold resources: parameter blocks, module parameters and entry-point parameters."""

import re

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main('

SCENE = """struct Sub { int4 c; StructuredBuffer<int> t; int first() { return t[0] + c.x; } }
struct Scene {
    int4 color; StructuredBuffer<int> items; int n; Sub sub; RWStructuredBuffer<int> o;
    int get(int i) { return items[i] * n + sub.first(); }
    int twice() { return get(1) + this.get(0); }
    int plain() { return n + color.y; }
    void put(int k, int v) { o[k] = v; }
}
int inner(Sub s) { return s.t[1] * s.c.y; }
int use(Scene m, int k) { return m.n + m.items[k] + inner(m.sub); }
int read(ParameterBlock<Scene> m) { return m.color.z + m.items[2]; }
ParameterBlock<Scene> g;
"""

PROGRAMS = {
    "a_parameter_block": (
        SCENE + MAIN + """) {
    g.o[0] = g.items[0] + g.n; g.put(1, use(g, 1)); g.o[2] = read(g); g.o[3] = g.twice() + g.plain();
    Scene m = g; g.o[4] = m.items[1] + m.color.w + inner(g.sub);
}""",
        # The numbers: color, n, sub.c. Then items, sub.t and o.
        [[1, 2, 3, 4, 5, 0, 0, 0, 6, 7, 8, 9], [10, 11, 12], [20, 21], [0] * 8],
        3,
        [15, 5 + 11 + 147, 15, (55 + 26) + (50 + 26) + 7, 11 + 4 + 147],
    ),
    "a_module_parameter": (
        """struct T { StructuredBuffer<int> a; int k; RWStructuredBuffer<int> b; int get(int i) { return a[i] + k; } };
uniform T g; uniform int x;
int f(T t) { return t.get(2) + t.a[0]; }
"""
        + MAIN
        + ") { g.b[0] = g.a[1] + g.k + x; g.b[1] = f(g); }",
        # GlobalParams, then a and b.
        [[5, 0, 0, 0, 7, 0, 0, 0], [10, 11, 12], [0] * 4],
        2,
        [23, 27],
    ),
    "a_constant_buffer_with_subscripts": (
        """struct A {
    RWStructuredBuffer<int> val; int k;
    __subscript(int x, int y)->int {
        get { return val[x * 3 + y] + k; }
        [nonmutating] set { val[x * 3 + y] = newValue; }
    }
    __subscript(int i)->int { get { return val[i]; } }
    property int first { get { return val[0]; } [nonmutating] set { val[0] = newValue; } }
}
ConstantBuffer<A> a;
"""
        + MAIN
        + """) {
    a[1, 2] = 7; a[0, 1] = a[1, 2] + 1; a[0, 2] += 4; a.first = 5; a[1, 0] = a.first + a[1]; }""",
        [[100, 0, 0, 0], [1, 2, 3, 0, 0, 0]],
        1,
        [5, 108, 107, 113, 0, 7],
    ),
}


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
@pytest.mark.parametrize("name", PROGRAMS)
def test_resources_and_numbers_have_the_bindings_of_slangc(tmp_path, name, target):
    source, buffers, written, expected = PROGRAMS[name]
    found = _results(tmp_path, target, source, ".slang", buffers)
    assert found[written][: len(expected)] == expected


def _translated(tmp_path, source, target):
    path = tmp_path / "program.slang"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_each_block_has_a_descriptor_set(tmp_path):
    source = (
        """struct M { float4 color; Texture2D tex; SamplerState smp; };
struct D { RWStructuredBuffer<float> z; };
RWStructuredBuffer<int> loose;
ParameterBlock<M> m; [[vk::binding(0, 5)]] ParameterBlock<D> d; ParameterBlock<D> e;
"""
        + MAIN
        + ") { loose[0] = 1; d.z[0] = m.tex.SampleLevel(m.smp, m.color.xy, 0).x; e.z[0] = 2; }"
    )
    written = _translated(tmp_path, source, "slang")
    slots = {
        name: (int(space), int(binding))
        for binding, space, name in re.findall(
            r"\[\[vk::binding\((\d+), (\d+)\)\]\][^;]*?(\w+)(?: : register\([^)]*\))?;",
            written,
        )
    }
    assert slots == {
        "loose": (0, 0),
        "m": (1, 0),
        "m_tex": (1, 1),
        "m_smp": (1, 2),
        "d_z": (5, 0),
        "e_z": (2, 0),
    }


def test_the_blocks_of_an_entry_point_are_module_parameters(tmp_path):
    source = (
        "struct U { int w; StructuredBuffer<int> e; }; RWStructuredBuffer<int> o;"
        + MAIN
        + "uniform ParameterBlock<U> u) { o[0] = u.w + u.e[3]; }"
    )
    assert "u.w + u_e[3]" in _translated(tmp_path, source, "slang")


def test_entry_point_parameters_keep_their_bindings(tmp_path):
    source = (
        "cbuffer Empty { }\nRWStructuredBuffer<int> o;"
        + MAIN
        + "[[vk::binding(9, 2)]] uniform StructuredBuffer<int> a, uniform StructuredBuffer<int> b)"
        " { o[0] = a[0] + b[0]; }"
    )
    written = _translated(tmp_path, source, "vulkan")
    slots = {
        (
            names,
            *re.findall(
                rf"OpDecorate {identifier} (?:DescriptorSet|Binding) (\d+)", written
            ),
        )
        for identifier, names in re.findall(r'OpName (%\d+) "([abo]|Empty)"', written)
    }
    assert slots == {("o", "0", "0"), ("a", "2", "9"), ("b", "0", "1")}


REFUSED = {
    "an_array_of_blocks": (
        "struct S { StructuredBuffer<int> a; } ParameterBlock<S> g[2]; RWStructuredBuffer<int> o;"
        + MAIN
        + ") { o[0] = g[1].a[0]; }",
        "the array 'g' of structures that hold resources",
    ),
    "a_changed_copy": (
        "struct S { StructuredBuffer<int> a; int k; int get() { return a[0] + k; } } ParameterBlock<S> g;"
        "RWStructuredBuffer<int> o;" + MAIN + ") { S s = g; s.k = 3; o[0] = s.get(); }",
        "a write to 's', a copy of a structure that holds resources",
    ),
}


@pytest.mark.parametrize("name", REFUSED)
def test_what_cannot_be_followed_is_refused(tmp_path, name):
    source, reason = REFUSED[name]
    with pytest.raises(Exception) as caught:
        _translated(tmp_path, source, "vulkan")
    assert reason in str(caught.value)
