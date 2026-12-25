"""Slang's loose shader parameters, typed byte-address accesses, matrix buffers, labeled breaks and function values.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import struct

import pytest

from crosstl.backend.import_refusals import SlangImportRefused
from tests.test_backend.test_slang.test_object_import import _written
from tests.test_translator.test_memory_views import _results

MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main() {'

PROGRAMS = {
    "labeled_breaks": (
        """RWStructuredBuffer<int> o;
int find(int n) {
    int s = 0;
    a: while (true) {
        b: for (int i = 0; i < 9; i++) {
            switch (i) {
                case 2: s += 10; break;
                case 5: break b;
                case 7: s += 100; break;
                default:
                    for (int k = 0; k < 3; k++) {
                        if (k + i == n) break a;
                        s += 1;
                    }
            }
            s += 1;
        }
        s += 1000;
        if (s > 2000) break;
    }
    return s;
}
""" + MAIN + " for (int q = 0; q < 8; q++) o[q] = find(q); }",
        [0, 1, 2, 6, 20, 21, 25, 2054],
    ),
    "function_values": (
        "RWStructuredBuffer<int> o;" + MAIN + """
    int c = 3;
    let f = (int x) => x * c;
    c = 100;
    o[0] = f(4);
    let g = (int x, int y) => f(x) + y * o[0];
    o[1] = g(1, 2);
}""",
        [12, 27],
    ),
    "matrix_buffers": (
        "RWStructuredBuffer<int> o; RWStructuredBuffer<float3x4> c;" + MAIN + """
    float3x4 k = c[1];
    k[2] = float4(1, 2, 3, 4);
    c[1] = k;
    o[0] = int(mul(k, float4(1, 0, 0, 1)).z);
    o[1] = int(c[1][2][3]);
}""",
        [5, 4],
    ),
    "type_tests": (
        """RWStructuredBuffer<int> o;
interface I { int f(); };
struct A : I { int v; int f() { return v; } };
struct B : I { int w; int f() { return w * 2; } };
int g<T : I>(T t) { if (t is A) return 100; return t.f(); }
""" + MAIN + " A a = {3}; B b = {4}; o[0] = g(a); o[1] = g(b); }",
        [100, 8],
    ),
    "typed_byte_accesses": (
        """RWStructuredBuffer<int> o; RWByteAddressBuffer c;
struct In { float2 a; int b; };
struct S { float a; uint64_t k; In i[2]; bool f; };
int next() { return 4; }
"""
        + MAIN
        + """
    c.Store<float>(0, 2.5);
    c.Store(4, float3(1.5, 2, 3));
    o[0] = int(c.Load<float>(0) * 2);
    o[1] = int(c.Load<float3>(next()).x * 2);
    S s;
    s.a = 1.25;
    s.k = 0x100000002ull;
    s.i[0] = {float2(1, 2), 3};
    s.i[1] = {float2(4, 5), 6};
    s.f = true;
    c.Store(64, s);
    S t = c.Load<S>(60 + next());
    o[2] = t.i[1].b + int(t.k >> 32) + (t.f ? 100 : 0);
    o[3] = int(c.Load(72));
    o[4] = int(c.Load(88));
    c.Store(16, -3);
    o[5] = c.Load<int2>(12).y + 10;
    float2x3 m = {1, 2, 3, 4, 5, 6};
    c.Store(0, m);
    o[6] = int(c.Load<float>(4));
    o[7] = int(c.Load<float2x3>(0)[1][0]);
}""",
        [5, 3, 107, 2, 3, 7, 4, 4],
    ),
}

PARAMETERS = """struct P { int a; int3 b; };
RWStructuredBuffer<int> o;
uniform P p;
int k;
bool flag;
static int q;
float3x2 m;
int arr[3];
[shader("compute")][numthreads(1, 1, 1)] void main() {
    q = 3;
    o[0] = p.a; o[1] = p.b.z; o[2] = k; o[3] = flag ? 1 : 0; o[4] = int(m[2][1]); o[5] = arr[2] + q;
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang"])
@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_programs_give_the_values_of_slangs_own_compiler(tmp_path, name, target):
    source, expected = PROGRAMS[name]
    count = 2 if "> c;" in source or "Buffer c;" in source else 1
    found = _results(tmp_path, target, source, ".slang", [[0] * 64] * count)
    assert found[0][: len(expected)] == expected


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_loose_parameters_are_read_from_the_block_the_host_sets(tmp_path, target):
    # slangc puts the loose parameters into one std140 block, bound before every other resource.
    block = [0] * 64
    block[0], block[6], block[8], block[9] = 5, 6, 7, 1
    # The columns of ``m`` start at bytes 48 and 64, and the elements of ``arr`` at 80, 96 and 112.
    block[18] = struct.unpack("<I", struct.pack("<f", 9.0))[0]
    block[28] = 11
    found = _results(tmp_path, target, PARAMETERS, ".slang", [block, [0] * 64])
    assert found[1][:6] == [5, 6, 7, 1, 9, 14]


def test_parameters_of_an_entry_point_are_push_constants():
    written = _written("""RWStructuredBuffer<float> o; uniform float e;
[shader("compute")][numthreads(1, 1, 1)] void main(uniform float e, uniform float2 g, uint3 id : SV_GroupID) {
    o[id.x] = e + g.y;
}""")
    assert "cbuffer GlobalParams @vk_binding(0, 0)" in written
    assert "cbuffer EntryPointParams @push_constant" in written
    assert "void main(uvec3 id" in written
    # The parameter hides the module's variable of the same name, so it gets a name of its own.
    assert "float e_2;" in written and "= e_2 + g.y;" in written


def test_static_and_resource_variables_stay_outside_the_block():
    written = _written(
        """static float s; Texture2D<float4> t; SamplerState smp; groupshared int w;
[vk::constant_id(1)] const int c = 4; static const int d = 2;
[shader("compute")][numthreads(1, 1, 1)] void main() { s = d + c; w = int(s); }"""
    )
    assert "GlobalParams" not in written


def test_a_stored_value_of_unknown_type_is_refused():
    with pytest.raises(SlangImportRefused, match="a value of unknown type"):
        _written(
            "RWByteAddressBuffer b;" + MAIN + " b.Store(0, somethingUndeclared(3)); }"
        )
