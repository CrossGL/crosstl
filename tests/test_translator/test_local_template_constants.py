"""Constants of a function or structure as template arguments, and templates over buffers.

``static const uint K = 4; scaled<K>(a)`` was refused or invalid in every target: the argument was kept as the name
``K``, which the instance of ``scaled`` doesn't know. ``vector<uint, K>`` became a vector of four floats. HLSL's values
were checked with DXC, Slang's with slangc.
"""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HLSL = """
RWStructuredBuffer<uint> o : register(u0);
RWStructuredBuffer<uint> n : register(u1);
%s
[numthreads(1, 1, 1)] void main() { %s }
"""
SLANG = HLSL.replace("[numthreads", '[shader("compute")] [numthreads')
CROSSGL = """
shader S {
    RWStructuredBuffer<uint> o @binding(0);
    RWStructuredBuffer<uint> n @binding(1);
    %s
    compute { @numthreads(1, 1, 1) void main() { %s } }
}
"""
# (declarations, body, the first values of ``o``); ``n`` holds 5, 9, 12, 3.
HLSL_PROGRAMS = {
    "functions": (
        "template<uint N> uint scaled(uint a) { return a * N; }",
        """static const uint K = 4; o[0] = scaled<K>(n[0]); o[1] = scaled<K + 1>(n[1]);
        { static const uint K = 2; o[2] = scaled<K>(n[0]); }
        const uint M = 7; o[3] = scaled<M>(1);""",
        [20, 45, 10, 7],
    ),
    "structures": (
        """template<typename T, int N> struct Vec {
            T v[N];
            T sum() { T s = (T)0; for (int i = 0; i < N; i++) s += v[i]; return s; }
        };""",
        """static const int K = 3; Vec<uint, K> a; for (int i = 0; i < K; i++) a.v[i] = n[i];
        o[0] = a.sum(); Vec<uint, K - 1> b; b.v[0] = 1; b.v[1] = 2; o[1] = b.sum();
        o[2] = sizeof(Vec<uint, K>);""",
        [26, 3, 12],
    ),
    "parameters": (
        """template<int N> uint inner(uint a) { return a * N; }
        template<int N> uint outer(uint a) {
            static const int K = N * 2;
            return inner<K>(a) + inner<K + 1>(a);
        }
        struct S {
            static const int K = 3;
            uint v;
            uint f() { return inner<K>(v); }
        };""",
        "S s; s.v = n[2]; o[0] = outer<3>(n[0]); o[1] = s.f(); o[2] = inner<S::K>(1);",
        [65, 36, 3],
    ),
    "scopes": (
        """static const int K = 2;
        template<int N> uint inner(uint a) { return a * N; }""",
        """{ uint K = n[0]; o[0] = inner<2>(K); }
        o[1] = inner<K>(n[1]);
        if (n[0] > 2) { static const int K = 9; o[2] = inner<K>(1); }
        o[3] = inner<K>(1); static const int64_t L = 5; o[4] = inner<int(L)>(2);""",
        [10, 18, 9, 2, 10],
    ),
    "types-of-values": (
        """enum E { A, B = 3 };
        typedef uint u32;
        template<E X> uint e(uint a) { return a + (uint)X; }
        template<bool H> uint halved(uint a) { if (H) return a / 2; return a; }
        template<int N> int moved(int a) { return a + N; }""",
        """const E w = B; o[0] = e<w>(n[0]);
        static const bool D = 3 > 2; o[1] = halved<D>(n[2]);
        const int L = -2; o[2] = moved<L>(int(n[0])); o[3] = moved<3 - L>(int(n[0]));
        const u32 Z = 7; static const uint M = (Z + 1) * 2; o[4] = moved<M>(0);""",
        [8, 6, 3, 10, 16],
    ),
    "vectors": (
        "",
        """static const int K = 3; vector<uint, K> v = vector<uint, K>(n[0], n[1], n[2]);
        o[0] = v.x + v[K - 1]; matrix<float, K, K - 1> m = (matrix<float, K, K - 1>)0;
        m[2][1] = 4; o[1] = uint(m[2][1]); vector<uint, K + 1> w = vector<uint, K + 1>(v, 7);
        o[2] = w.w; o[3] = sizeof(vector<uint, K>);""",
        [17, 4, 7, 12],
    ),
    "buffers": (
        """template<typename T> T first(RWStructuredBuffer<T> b) { return b[0]; }
        template<typename T> void put(RWStructuredBuffer<T> b, uint i, T v) { b[i] = v; }
        template<typename B> uint head(B b) { return b[1]; }""",
        "o[0] = first(n); put(o, 1, n[1]); put<uint>(o, 2, n[2]); o[3] = head(n);",
        [5, 9, 12, 9],
    ),
}
SLANG_PROGRAMS = {
    "functions": (
        "uint h<let N : uint>(uint a) { return a * N; }",
        """static const uint K = 4; o[0] = h<K>(n[0]); o[1] = h<K + 1>(n[1]);
        { static const uint K = 2; o[2] = h<K>(n[0]); } o[3] = h<K * 2>(1);""",
        [20, 45, 10, 8],
    ),
    "structures": (
        "struct Vec<T, let N : int> { T v[N]; };",
        """static const int K = 3, M = K + 1; Vec<uint, K> a; a.v[2] = n[1]; o[0] = a.v[2];
        Vec<uint, M> b; b.v[3] = n[2]; o[1] = b.v[3];
        vector<uint, K> q = vector<uint, K>(1, 2, n[0]); o[2] = q[2];""",
        [9, 12, 5],
    ),
    "enumerations": (
        """enum E { A, B = 3 };
        int neg<let N : int>(int a) { return a + N; }
        uint e<let X : E>(uint a) { return a + uint(X); }
        uint outer<let N : int>(int a) { static const int K = N * 2; return uint(neg<K>(a)); }""",
        """static const int L = -2; o[0] = neg<L>(int(n[0]));
        static const E w = E.B; o[1] = e<w>(1); o[2] = outer<5>(int(n[0]));""",
        [3, 4, 15],
    ),
    "conversions": (
        """T conv<T : __BuiltinIntegerType>(float a) { return __intCast<T>(int(a)); }
        T re<T : __BuiltinFloatingPointType>(uint a) { return __realCast<T>(a); }
        T pick<T, let I : int = 1>(T a[3]) { return a[I]; }""",
        """o[0] = conv<uint>(3.7f + n[0]); o[1] = uint(re<float>(n[1]) * 1.5f);
        uint a[3] = { 4, 5, 6 }; o[2] = pick(a); o[3] = pick<uint, 2>(a);""",
        [8, 13, 5, 6],
    ),
}
CROSSGL_PROGRAMS = {
    "functions": (
        "generic<N> uint scaled(uint a) { return a * uint(N); }",
        """const uint K = 4u; o[0] = scaled<K>(n[0]); o[1] = scaled<K + 1u>(n[1]);
        { const uint K = 2u; o[2] = scaled<K>(n[0]); } o[3] = scaled<K * 2u>(1u);""",
        [20, 45, 10, 8],
    ),
    "structures": (
        "generic<T, N> struct Vec { T v[N]; };",
        """const int K = 3; const int M = K + 1; Vec<uint, K> a; a.v[2] = n[1]; o[0] = a.v[2];
        Vec<uint, M> b; b.v[3] = n[2]; o[1] = b.v[3];
        Vec<uint, K * 2> c; c.v[5] = 7u; o[2] = c.v[5];""",
        [9, 12, 7],
    ),
    "scopes": (
        """const int K = 7;
        generic<N> int moved(int a) { return a + N; }
        generic<N> int outer(int a) { const int K = N * 2; return moved<K>(a); }""",
        """const int L = -2; o[0] = uint(moved<L>(int(n[0]))); o[1] = uint(moved<K>(1));
        for (int i = 0; i < 2; i++) { const int K = 3; o[2 + i] = uint(moved<K>(i)); }
        o[4] = uint(outer<5>(int(n[0]))); o[5] = uint(moved<K - L>(1));""",
        [3, 8, 3, 4, 15, 10],
    ),
    "buffers": (
        """generic<T> T first(RWStructuredBuffer<T> b) { return b[0]; }
        generic<T> void put(RWStructuredBuffer<T> b, uint i, T v) { b[i] = v; }""",
        "o[0] = first(n); put(o, 1u, n[1]);",
        [5, 9],
    ),
}
PROGRAMS = [
    pytest.param(source, suffix, program, id=f"{suffix[1:]}-{name}")
    for source, suffix, programs in (
        (HLSL, ".hlsl", HLSL_PROGRAMS),
        (SLANG, ".slang", SLANG_PROGRAMS),
        (CROSSGL, ".cgl", CROSSGL_PROGRAMS),
    )
    for name, program in programs.items()
]
BUFFERS = [("I", [0] * 8), ("I", [5, 9, 12, 3])]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize(("source", "suffix", "program"), PROGRAMS)
def test_template_arguments_name_local_constants(
    tmp_path, source, suffix, program, target
):
    declarations, body, wanted = program
    values, _ = kernel_values(
        tmp_path,
        source % (declarations, body),
        target,
        BUFFERS,
        1,
        suffix=suffix,
        dx_layout=target == "directx",
    )
    assert list(values)[: len(wanted)] == wanted


@pytest.mark.parametrize(("source", "suffix", "program"), PROGRAMS)
def test_metal_output_has_the_values_of_local_constants(
    tmp_path, source, suffix, program
):
    declarations, body, wanted = program
    path = tmp_path / f"program{suffix}"
    path.write_text(source % (declarations, body))
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    options = {"threadgroup_size": [1, 1, 1]}
    values, _ = kernel_values(
        tmp_path, metal, "vulkan", BUFFERS, 1, source_options=options
    )
    assert list(values)[: len(wanted)] == wanted


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_slang_generics_move_bytes_of_their_type(tmp_path, target):
    source = """
    RWStructuredBuffer<uint> o : register(u0);
    RWByteAddressBuffer w : register(u1);
    uint list<T>(uint at, T v) { w.Store<T>(at, v); return at + sizeof(T); }
    uint plain<T>(uint at, T v) { w.Store(at, v); return at + sizeof(T); }
    T back<T>(uint at) { return w.Load<T>(at); }
    [shader("compute")] [numthreads(1, 1, 1)] void main() {
        uint p = list(0, 5u); p = list(p, uint2(1, 9)); p = plain(p, 1.5f);
        o[0] = p; o[1] = back<uint2>(4).y; o[2] = back<uint>(0) + uint(back<float>(12) * 2);
    }
    """
    buffers = [("I", [0] * 4), ("I", [0] * 4)]
    values, _ = kernel_values(tmp_path, source, target, buffers, 1, suffix=".slang")
    assert list(values)[:3] == [16, 9, 8]
