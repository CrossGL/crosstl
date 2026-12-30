"""16-bit values, matrices and the structures that hold them in HLSL's byte-address buffers.

``Load<T>`` and ``Store<T>`` move the bytes of ``T``. The expected bytes are packed here by HLSL's rules: a component
starts at a multiple of its size, a structure at one of its widest component's.
"""

import struct

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values, run_code
from tools.coverage import validators

BUFFERS = """RWByteAddressBuffer b : register(u0);
RWStructuredBuffer<uint> o : register(u1);
"""
MIXED = f"""struct S {{ float16_t a; uint16_t3 b; float c; int16_t d; bool e; float16_t f[3]; double g; }};
{BUFFERS}[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    S s = b.Load<S>(id.x * 40);
    s.a += 1;
    s.b = s.b.zxy + uint16_t3(1, 2, 3);
    s.d = -s.d;
    s.f[1] *= 2;
    b.Store<S>(200 + id.x * 40, s);
    o[id.x] = uint(int(s.d)) + s.b.x;
}}
"""
HALVES = f"""struct N {{ float16_t3 p; uint16_t q; int16_t r; }};
{BUFFERS}[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    N n = b.Load<N>(id.x * 10 + 2);
    n.p = n.p.zyx;
    n.r = -n.r;
    b.Store<N>(id.x * 10 + 102, n);
    o[id.x] = n.q;
}}
"""
PLAIN = f"""{BUFFERS}[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{
    uint16_t u = b.Load<uint16_t>(id.x * 2);
    b.Store<uint16_t>(64 + id.x * 2, u + 1);
    b.Store(98 + id.x * 2, int16_t(0) - int16_t(id.x));
    float16_t2 pair = b.Load<vector<float16_t, 2> >(id.x * 2 + 20);
    b.Store<float16_t2>(130 + id.x * 4, pair * 2);
    o[id.x] = uint(b.Load<int16_t>(id.x * 2)) >> 4;
}}
"""
MATRICES = f"""struct M {{ float16_t2x3 h; row_major int2x3 i; bool2x2 f; double2x2 d; column_major float3x2 u; }};
{BUFFERS}[numthreads(1, 1, 1)]
void main() {{
    M m = b.Load<M>(0);
    o[0] = uint(m.h[1][2] * 4);
    o[1] = uint(m.i[1][0]);
    o[2] = m.f[0][1] ? 1u : 0u;
    o[3] = uint(m.d[1][0]);
    m.u[2][0] += 1;
    m.h[0][1] = 9;
    b.Store<M>(128, m);
}}
"""


def _words(data, size):
    return list(struct.unpack(f"<{size // 4}I", bytes(data).ljust(size, b"\0")))


def _bytes(words):
    return struct.pack(f"<{len(words)}I", *words)


def _run(tmp_path, source, target, memory, groups=1):
    buffers = [("I", memory), ("I", [0] * 8)]
    if target == "dxc":
        if not validators.available("hlsl"):
            pytest.skip("needs DXC")
        return run_code(tmp_path, "hlsl", source, buffers, groups, dx_layout=True)
    return kernel_values(
        tmp_path,
        source,
        target,
        buffers,
        groups,
        suffix=".hlsl",
        dx_layout=target == "directx",
    )


# DXC's own SPIR-V is the reference; WGSL has no doubles.
TARGETS = ["dxc", *(target for target in VALUE_TARGETS if target != "rust")]
WITHOUT_WGSL = [target for target in TARGETS if target != "wgsl"]
PACKED = "<e3Hfhxxi3exxxxxxd"


@pytest.mark.parametrize("target", WITHOUT_WGSL)
def test_structures_with_16_bit_members(tmp_path, target):
    size = struct.calcsize(PACKED)
    assert size == 40
    rows = [
        (
            1.5 + k,
            10 * k + 1,
            10 * k + 2,
            65000 + k,
            0.25 * k,
            100 - k,
            k % 2,
            k,
            -k,
            6.5,
            1e9 + k,
        )
        for k in range(4)
    ]
    data = (
        b"".join(struct.pack(PACKED, *row) for row in rows).ljust(200, b"\0")
        + b"\xab" * 160
    )
    memory, seen = _run(tmp_path, MIXED, target, _words(data, 360))
    stored = _bytes(memory)[200:]
    for k, row in enumerate(rows):
        element = stored[40 * k : 40 * k + 40]
        b = ((row[3] + 1) % 65536, row[1] + 2, row[2] + 3)
        expected = (
            row[0] + 1,
            *b,
            row[4],
            -row[5],
            row[6],
            row[7],
            row[8] * 2,
            *row[9:],
        )
        assert struct.unpack(PACKED, element) == expected
        # The bytes between the members belong to nobody.
        assert element[14:16] == b"\xab" * 2 and element[26:32] == b"\xab" * 6
        assert seen[k] == (b[0] - row[5]) % 2**32


@pytest.mark.parametrize("target", TARGETS)
def test_a_structure_of_halves_starts_at_any_even_address(tmp_path, target):
    rows = [(0.5 * k, 1.0 + k, -2.0 * k, 7 + k, 300 * k) for k in range(4)]
    data = b"\1\2" + b"".join(struct.pack("<3eHh", *row) for row in rows)
    data = data.ljust(100, b"\0") + b"\xcd" * 48
    memory, seen = _run(tmp_path, HALVES, target, _words(data, 148))
    stored = _bytes(memory)[100:]
    for k, (x, y, z, q, r) in enumerate(rows):
        assert struct.unpack_from("<3eHh", stored, 2 + 10 * k) == (z, y, x, q, -r)
    assert stored[:2] == b"\xcd" * 2 and stored[42:] == b"\xcd" * 6
    assert seen[:4] == [7, 8, 9, 10]


# DXC's SPIR-V writes both halves of a word for one, so two invocations race; its DXIL and our output do not.
@pytest.mark.parametrize("target", TARGETS[1:])
def test_invocations_store_neighbouring_halves(tmp_path, target):
    values = [1, 65535, 40000, 3, 4, 32768, 6, 7, 8, 9]
    halves = [0.5, 1.0, -2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    data = struct.pack("<10H9e", *values, *halves)
    memory, seen = _run(tmp_path, PLAIN, target, _words(data, 180))
    stored = _bytes(memory)
    assert list(struct.unpack_from("<8H", stored, 64)) == [
        (value + 1) % 65536 for value in values[:8]
    ]
    assert list(struct.unpack_from("<8h", stored, 98)) == [-k for k in range(8)]
    pairs = [2 * half for k in range(8) for half in halves[k : k + 2]]
    assert list(struct.unpack_from("<16e", stored, 130)) == pairs
    signed = struct.unpack("<8h", struct.pack("<8H", *values[:8]))
    assert seen == [(value % 2**32) >> 4 for value in signed]


# DXC's SPIR-V reads matrices of byte-address buffers by rows, unlike its DXIL, so it is no reference here.
@pytest.mark.parametrize("target", WITHOUT_WGSL[1:])
def test_matrices_of_structures_keep_their_order(tmp_path, target):
    layout = "<6e6i4i4x4d6f"
    halves = [1.0, 2.0, 3.0, 4.0, 5.0, 6.25]
    rest = [
        *range(10, 16),
        0,
        1,
        1,
        0,
        100.0,
        101.0,
        102.0,
        103.0,
        *(k / 2 for k in range(6)),
    ]
    assert struct.calcsize(layout) == 112
    data = struct.pack(layout, *halves, *rest)
    memory, seen = _run(tmp_path, MATRICES, target, _words(data, 240))
    # h[1][2] ends the last column, i[1][0] begins the second row, f[0][1] and d[1][0] follow their columns.
    assert seen[:4] == [25, 13, 1, 101]
    halves[2] = 9.0
    rest[-4] += 1
    assert _bytes(memory)[128:] == struct.pack(layout, *halves, *rest)
