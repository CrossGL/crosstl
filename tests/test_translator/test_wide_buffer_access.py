"""64-bit integers and doubles in buffers: atomics, and loads and stores of byte-address buffers."""

import pytest

import crosstl
from crosstl.backend.import_refusals import DirectXImportRefused
from tests.test_translator.test_memory_views import _results

ATOMICS = """RWStructuredBuffer<uint64_t> b : register(u1);
RWStructuredBuffer<int64_t> c : register(u2);
RWStructuredBuffer<uint> r : register(u0);
groupshared uint64_t g;
[numthreads(4,1,1)] void main(uint3 t : SV_DispatchThreadID) { uint64_t o; if (t.x==0) g = 0; GroupMemoryBarrierWithGroupSync(); InterlockedAdd(g, 0x100000000ull); GroupMemoryBarrierWithGroupSync();
InterlockedAdd(b[0], 0x1ffffffffull, o); InterlockedXor(b[1], 7ull << 33); InterlockedOr(b[2], 1ull << (40+t.x)); InterlockedAnd(b[3], ~(1ull << (40+t.x)));
InterlockedMin(c[0], int64_t(t.x) - 0x100000000ll); InterlockedMax(c[1], -(int64_t)t.x); uint64_t e; InterlockedCompareExchange(b[4+t.x], 1ull, 5ull, e); InterlockedExchange(b[8+t.x], 9ull<<32, e); r[t.x] = uint(e) + uint(g >> 32); }"""
BYTES = """struct S { uint a; uint64_t b; float c; };
struct T { float x; S s[2]; double d; int64_t2 v; };
RWByteAddressBuffer r : register(u0);
RWStructuredBuffer<uint> o : register(u1);
[numthreads(1,1,1)] void main() {
 uint64_t a = r.Load<uint64_t>(0); r.Store<uint64_t>(8, a + 1); r.Store(16, a * 2); int64_t2 q = r.Load<int64_t2>(0); r.Store(24, -q);
 double d = 1.5; r.Store<double>(40, d); o[0] = uint(r.Load<double>(40) * 4);
 T t = r.Load<T>(0); o[1] = uint(t.s[1].b >> 32); o[2] = uint(t.v.y); t.s[0].b = 77; r.Store<T>(64, t); }"""
TARGETS = ["vulkan", "opengl", "slang", "directx"]


@pytest.mark.parametrize("target", TARGETS)
def test_atomics_on_64_bit_integers(tmp_path, target):
    wide = [0] * 6 + [0xFFFFFFFF] * 2 + [1, 0] * 4 + [3, 0] * 4
    r, b, c = _results(tmp_path, target, ATOMICS, ".hlsl", [[0] * 4, wide, [0] * 4])
    assert r == [7] * 4
    # Four additions of 2**33 - 1, whose carries reach the high word.
    assert b[:2] == [0xFFFFFFFC, 7]
    assert b[2:8] == [0, 0, 0, 0xF00, 0xFFFFFFFF, 0xFFFFF0FF]
    assert b[8:] == [5, 0] * 4 + [0, 9] * 4
    # The signed minimum is below zero, and the signed maximum stays 0.
    assert c == [0, 0xFFFFFFFF, 0, 0]


@pytest.mark.parametrize("target", TARGETS)
def test_byte_address_values_with_64_bit_components(tmp_path, target):
    words = [0xFFFFFFFF, 0, *range(100, 138)]
    memory, result = _results(tmp_path, target, BYTES, ".hlsl", [words, [0] * 4])
    # DXC gives the same words for the source.
    assert memory[2:12] == [
        0,
        1,
        0xFFFFFFFE,
        1,
        1,
        0xFFFFFFFF,
        0,
        0xFFFFFFFF,
        0,
        0x3FF80000,
    ]
    # The structure starts at byte 64; its padding keeps the old words.
    assert memory[16:20] == [0xFFFFFFFF, 115, 0, 117]
    assert memory[20:24] == [77, 0, 1, 121]
    assert result == [6, 0x3FF80000, 116, 0]


def test_a_matrix_of_its_own_stays_refused(tmp_path):
    # DXC's DXIL loads such a matrix by rows and stores it by columns.
    path = tmp_path / "probe.hlsl"
    path.write_text(
        "RWByteAddressBuffer r;\n[numthreads(1,1,1)] void main() { r.Store<float2x2>(0, float2x2(1, 2, 3, 4)); }"
    )
    with pytest.raises(DirectXImportRefused, match="only scalar and vector types"):
        crosstl.translate(str(path), backend="opengl")
