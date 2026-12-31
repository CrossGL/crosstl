"""HLSL 2021 templates: sizes, specializations by value, stored structures, methods of a parameter's type.

DXC computed the expected values (``dxc -T cs_6_2 -enable-16bit-types -HV 2021``).
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

INPUT = [5, 9, 12, 3]
PROGRAM = """
{declarations}
RWStructuredBuffer<uint> o : register(u0);
RWStructuredBuffer<uint> n : register(u1);
{resources}
[numthreads(1, 1, 1)] void main() {{ {body} }}
"""

SIZES_IN_TEMPLATES = """
struct Q { float3 a; uint b; };
template<typename T> uint bytes(T a) { return sizeof(T); }
template<> uint bytes<int>(int a) { return 100 + sizeof(a); }
template<typename T, int N> struct Block {
    T v[N];
    uint bytes() { return sizeof(T) * N; }
    static uint one() { return sizeof(T); }
};
"""
SIZES_OF_STRUCTURES = """
struct Bits { uint a : 3; uint b : 9; uint c; };
struct Halves { float16_t a; float16_t3 b; float c; };
struct Mixed { float a; int2x3 m; bool f; uint64_t w; row_major float4x3 r; };
struct Derived : Halves { uint z; };
template<typename T> struct Pair { T a; uint b; };
struct Nested { Pair<uint3> p[2]; float16_t h; };
"""
SPECIALIZATIONS_BY_VALUE = """
static const uint TWO = 2;
enum Mode { SLOW, FAST };
template<uint N> uint scaled(uint a) { return a * N; }
template<> uint scaled<2>(uint a) { return a + 100; }
template<uint N> uint sum(uint a) { return a + sum<N - 1>(a); }
template<> uint sum<0>(uint a) { return 1; }
template<int N, typename T> T moved(T a) { return a + T(N); }
template<> int moved<-1, int>(int a) { return a * 7; }
template<Mode M> uint mode(uint a) { return a; }
template<> uint mode<FAST>(uint a) { return a + 50; }
"""
OPERATIONS_OF_THE_TYPE = """
struct Scale { uint k; uint eval(uint x) { return x * k; } };
struct Shift { uint k; uint eval(uint x) { return x + k; } };
struct Mod {
    uint v;
    Mod operator+(Mod b) { Mod r; r.v = (v + b.v) % 7; return r; }
    bool operator<(Mod b) { return v < b.v; }
};
template<typename F> uint twice(F f, uint x) { return f.eval(f.eval(x)); }
template<typename F, typename G> struct Chain { F f; G g; uint eval(uint x) { return g.eval(f.eval(x)); } };
template<typename T> T total(T a[3]) { T s = a[0]; for (int i = 1; i < 3; i++) s = s + a[i]; return s; }
template<typename T> T least(T a, T b) { if (b < a) return b; return a; }
"""
RESULTS_AND_DEFAULTS = """
template<typename T> struct Opt { bool has; T v; T orElse(T d) { return has ? v : d; } };
template<typename T> Opt<T> some(T v) { Opt<T> r; r.has = true; r.v = v; return r; }
template<typename T> Opt<T> none() { Opt<T> r; r.has = false; r.v = (T)0; return r; }
template<typename T, int N = 3> T power(T a) { T s = a; for (int i = 1; i < N; i++) s = s * a; return s; }
template<bool HALF> uint part(uint a) { if (HALF) return a / 2; return a; }
"""
WRITTEN_MEMORY = """
groupshared uint shared_words[4];
groupshared float shared_floats[2];
template<typename T> void bump(inout T a, T b) { a = a + b; }
template<typename T> void split(T a, out T low, out T high) { low = a - (T)1; high = a + (T)1; }
template<typename T> void put(uint i, T v) { shared_words[i] = shared_words[i] + uint(v); }
template<typename T, uint N> void fill(inout T a[N], T v) { for (uint i = 0; i < N; i++) a[i] = v + (T)i; }
"""
TYPES_OF_RESULTS = """
template<typename T> struct Two { T v; T w; };
template<typename T> T added(T a, T b) { return a + b; }
template<typename T> T joined(Two<T> a) { return a.v + a.w; }
template<typename T> T lanes(vector<T, 2> a) { return a.x + a.y; }
template<typename T> vector<T, 2> both(T a) { return vector<T, 2>(a, a + (T)1); }
template<typename T, int N> T total(T a[N]) { T s = a[0]; for (int i = 1; i < N; i++) s = s + a[i]; return s; }
"""
PROGRAMS = {
    "sizes-in-templates": (
        SIZES_IN_TEMPLATES,
        """
        Q q = (Q)0; Block<float2, 3> b = (Block<float2, 3>)0;
        o[0] = bytes(1.5f) + 10 * bytes(q);
        o[1] = bytes(int(n[0]));
        o[2] = b.bytes();
        o[3] = Block<uint3, 2>::one();
        o[4] = bytes(n[0] > 1) + 10 * bytes(float2x3(1, 2, 3, 4, 5, 6));
        o[5] = sizeof(b);
        o[6] = -9 / sizeof(float);
        o[7] = sizeof(q.a) * n[1];
        """,
        [164, 104, 24, 12, 244, 24, 1073741821, 108],
    ),
    "sizes-of-structures": (
        SIZES_OF_STRUCTURES,
        """
        o[0] = sizeof(Bits); o[1] = sizeof(Halves); o[2] = sizeof(Mixed); o[3] = sizeof(Derived);
        o[4] = sizeof(Pair<float16_t>); o[5] = sizeof(Nested);
        Pair<uint64_t> p; p.b = n[0]; o[6] = sizeof(p) + p.b;
        o[7] = sizeof(float16_t3x3) + 100 * sizeof(bool3);
        """,
        [8, 12, 88, 16, 8, 36, 21, 1218],
    ),
    "specializations-by-value": (
        SPECIALIZATIONS_BY_VALUE,
        """
        o[0] = scaled<2>(n[0]); o[1] = scaled<TWO>(n[1]); o[2] = scaled<TWO + 1>(n[1]); o[3] = sum<3>(n[2]);
        o[4] = moved<-1>(int(n[0])); o[5] = uint(moved<-1>(float(n[1])));
        o[6] = mode<SLOW>(n[3]); o[7] = mode<FAST>(n[3]);
        """,
        [105, 109, 27, 37, 35, 8, 3, 53],
    ),
    "operations-of-the-type": (
        OPERATIONS_OF_THE_TYPE,
        """
        Scale s; s.k = n[0]; Shift t; t.k = n[1];
        o[0] = twice(s, n[2]); o[1] = twice(t, n[2]);
        Chain<Scale, Shift> c; c.f = s; c.g = t; o[2] = twice(c, n[3]);
        Mod m[3]; for (int i = 0; i < 3; i++) m[i].v = n[i];
        o[3] = total(m).v; uint words[3] = {n[0], n[1], n[2]}; o[4] = total(words);
        o[5] = least(m[0], m[1]).v; o[6] = least(n[2], n[3]); o[7] = uint(least(2.5f, 1.5f) * 2);
        """,
        [300, 30, 129, 5, 26, 5, 3, 3],
    ),
    "results-and-defaults": (
        RESULTS_AND_DEFAULTS,
        """
        o[0] = some(n[0]).orElse(7); o[1] = none<uint>().orElse(7); o[2] = some(n[1]).v;
        o[3] = uint(none<float2>().orElse(float2(n[2], n[3])).y);
        o[4] = power(n[0]); o[5] = uint(power<float, 2>(1.5f) * 4); o[6] = part<true>(n[2]); o[7] = part<false>(n[2]);
        """,
        [5, 7, 9, 3, 125, 9, 6, 12],
    ),
    "written-memory": (
        WRITTEN_MEMORY,
        """
        uint k = n[0]; bump(k, n[1]); o[0] = k;
        float2 v = float2(n[0], n[1]); bump(v, float2(1, 2)); o[1] = uint(v.x * v.y);
        uint low, high; split(n[2], low, high); o[2] = low * 100 + high;
        for (uint i = 0; i < 4; i++) shared_words[i] = n[i];
        put(1, 3.5f); put(2, n[3]); o[3] = shared_words[1]; o[4] = shared_words[2];
        shared_floats[1] = n[3]; bump(shared_floats[1], 0.5f); o[5] = uint(shared_floats[1] * 2);
        uint3 words = n[1]; uint a[3]; fill(a, words.x); o[6] = a[0] * 100 + a[2];
        float2 b[2]; fill(b, (float2)n[0]); o[7] = uint(b[1].x + b[0].y);
        """,
        [14, 66, 1113, 12, 15, 7, 911, 11],
    ),
    "types-of-results": (
        TYPES_OF_RESULTS,
        # The products don't fit into the 24 bits of a float, and -9 / 14u is unsigned.
        """
        Two<uint2> q; q.v = uint2(n[0], 0x7000001); q.w = 1; uint2 a[2] = {uint2(n[0], 1), uint2(2, n[1])};
        o[0] = dot(joined(q), uint2(1, 16)); o[1] = dot(both(n[1]), uint2(0x1000001, 1));
        o[2] = dot(added(a[0], a[1]), uint2(0x1000001, 1)); o[3] = dot(total(a), uint2(1, 0x1000001));
        o[4] = -9 / added<uint>(n[0], 9); o[5] = -9 / lanes(a[1]);
        o[6] = uint((added<int>(int(n[0]), -9) / 2) >> 1); o[7] = both(n[3])[1];
        """,
        [
            1879048230,
            150994963,
            117440529,
            167772177,
            306783377,
            390451571,
            4294967295,
            4,
        ],
    ),
}
VALUES = [("I", [0] * 8), ("I", INPUT)]


def _results(tmp_path, target, declarations, resources, body, buffers):
    source = PROGRAM.format(declarations=declarations, resources=resources, body=body)
    return kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        1,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )


@pytest.mark.parametrize("program", PROGRAMS)
@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_templates_have_dxc_s_sizes_and_specializations(tmp_path, target, program):
    declarations, body, expected = PROGRAMS[program]
    results = _results(tmp_path, target, declarations, "", body, VALUES)
    assert [*results[0]] == expected


BYTES = """
struct Q { float3 a; uint b; };
template<typename T> struct Pair { T a; uint b; };
"""
BYTE_FUNCTIONS = """
RWByteAddressBuffer w : register(u2);
template<typename T> T get(uint i) { return w.Load<T>(i * sizeof(T)); }
template<typename T> void put(uint i, T v) { w.Store<T>(i * sizeof(T), v); }
template<typename T> void append(uint at, T v) { w.Store(at, v); }
template<typename T> struct List { uint first; T at(uint i) { return w.Load<T>(first + i * sizeof(T)); } };
"""


@pytest.mark.parametrize(
    "target", sorted(target for target in VALUE_TARGETS if target != "rust")
)
def test_templates_load_and_store_the_bytes_of_their_type(tmp_path, target):
    body = """
        Q q; q.a = 5; q.b = n[0]; put(1, q); o[0] = get<Q>(1).b;
        put(9, uint2(1, n[1])); o[1] = get<uint2>(9).y;
        List<Q> l; l.first = 0; o[2] = l.at(1).b;
        append(0, n[2]); append(4, uint3(1, 2, 3));
        Pair<uint2> p; p.a = uint2(7, 8); p.b = n[3]; w.Store(80, p); o[3] = w.Load<Pair<uint2> >(80).b;
    """
    buffers = [*VALUES, ("I", [0] * 24)]
    results = _results(tmp_path, target, BYTES, BYTE_FUNCTIONS, body, buffers)
    assert [*results[0]][:4] == [5, 9, 5, 3]
    five = 0x40A00000
    expected = [12, 1, 2, 3, five, five, five, 5, *[0] * 10, 1, 9, 7, 8, 3, 0]
    assert [*results[2]] == expected


STORED = {
    "pair": (
        "template<typename T> struct Pair { T a; uint b; };",
        "Pair<uint2>",
        "r[1].b = n[3]; r[0].a = uint2(1, 2);",
        {0: 1, 1: 2, 5: 3},
    ),
    "array": (
        "template<typename T, int N> struct Two { T a[N]; uint b; };",
        "Two<uint3, 2>",
        "r[1].b = n[3]; r[0].a[1] = uint3(1, 2, 3);",
        {3: 1, 4: 2, 5: 3, 13: 3},
    ),
    "nested": (
        "template<typename T> struct In { T a; uint b; }; template<typename T> struct Out { In<T> i; uint2 c; };",
        "Out<uint3>",
        "r[1].i.b = n[3]; r[0].c = uint2(1, 2);",
        {4: 1, 5: 2, 9: 3},
    ),
    "member": (
        "template<typename T> struct In { T a; uint b; }; struct K { uint z; In<uint3> i[2]; uint2 c; };",
        "K",
        "K k = r[0]; k.i[1].b = n[3]; k.i[0].a = uint3(1, 2, 3); r[1] = k;",
        {12: 1, 13: 2, 14: 3, 19: 3},
    ),
}


@pytest.mark.parametrize("program", STORED)
@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_buffers_of_template_structures_have_direct3d_s_layout(
    tmp_path, target, program
):
    declarations, element, body, written = STORED[program]
    resources = f"RWStructuredBuffer<{element} > r : register(u2);"
    buffers = [*VALUES, ("I", [0] * 32)]
    results = _results(
        tmp_path, target, declarations, resources, body + " o[0] = n[0];", buffers
    )
    assert [*results[2]] == [written.get(index, 0) for index in range(32)]


CROSSGL = """
shader main {{
    RWStructuredBuffer<uint> o @binding(0);
    RWStructuredBuffer<uint> n @binding(1);
    const uint K = 2;
    {functions}
    compute {{ @ numthreads(1, 1, 1) void main() {{ {body} }} }}
}}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_crossgl_generics_compare_value_arguments_by_number(tmp_path, target):
    source = CROSSGL.format(
        functions="""
        generic<N> uint sum(uint a) { return a + sum<N - 1>(a); }
        uint sum_0(uint a) @ explicit_specialization(sum, 0) { return 1u; }
        generic<N> uint h(uint a) { return a * N; }
        uint h_2(uint a) @ explicit_specialization(h, 2) { return a + 100u; }
        generic<N> int g(int a) { return a * N; }
        int g_1(int a) @ explicit_specialization(g, -1) { return a + 50; }
        """,
        body="""
        o[0] = sum<2>(n[2]); o[1] = sum<3u>(n[1]);
        o[2] = h<2u>(n[2]); o[3] = h<K>(n[1]); o[4] = h<K + 1>(n[1]); o[5] = h<0x2>(n[0]);
        o[6] = uint(g<-1>(int(n[2]))); o[7] = uint(g<3>(int(n[1])));
        """,
    )
    results = kernel_values(
        tmp_path,
        source,
        target,
        VALUES,
        1,
        suffix=".cgl",
        dx_layout=target == "directx",
    )
    assert [*results[0]] == [25, 28, 112, 109, 27, 105, 62, 27]


@pytest.mark.parametrize("target", ["metal", "directx", "opengl", "vulkan", "wgsl"])
def test_recursion_without_an_end_is_refused(tmp_path, target):
    path = tmp_path / "endless.cgl"
    path.write_text(
        CROSSGL.format(
            functions="generic<N> uint h(uint a) { return a + h<N + 1>(a); }",
            body="o[0] = h<2>(n[2]);",
        )
    )
    with pytest.raises(ValueError, match="without an end"):
        crosstl.translate(str(path), target)


@pytest.mark.parametrize("program", ["operations-of-the-type", "written-memory"])
def test_metal_output_of_templates_keeps_its_values(tmp_path, program):
    path = tmp_path / "templates.hlsl"
    declarations, body, expected = PROGRAMS[program]
    path.write_text(PROGRAM.format(declarations=declarations, resources="", body=body))
    metal = crosstl.translate(str(path), "metal")
    options = {"threadgroup_size": [1, 1, 1]}
    results = kernel_values(
        tmp_path, metal, "vulkan", VALUES, 1, source_options=options
    )
    assert [*results[0]] == expected


def test_metal_and_opencl_output_hold_the_computed_sizes(tmp_path):
    path = tmp_path / "sizes.hlsl"
    declarations, body, _ = PROGRAMS["sizes-in-templates"]
    path.write_text(PROGRAM.format(declarations=declarations, resources="", body=body))
    for target in ("metal", "opencl"):
        code = crosstl.translate(str(path), target)
        assert "sizeof" not in code
        if validators.available(target):
            verdict = validators.validate(target, code)
            assert verdict.accepted, verdict.log
