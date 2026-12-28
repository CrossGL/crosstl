"""Bit-fields of Metal structures (``uint kind : 4;``) lie in the bytes that Clang gives them."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics import BitFieldUnsupportedError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
# rust-gpu blocks have no values of one or two bytes.
NARROW_TARGETS = [target for target in VALUE_TARGETS if target != "rust"]


def _run(tmp_path, source, target, *buffers, groups=1):
    return kernel_values(
        tmp_path, HEADER + source, target, list(buffers), groups, dx_layout=True
    )


def _words(data):
    return "I", list(struct.unpack(f"<{len(data) // 4}I", data))


@pytest.mark.parametrize("target", NARROW_TARGETS)
def test_a_buffer_is_read_where_the_host_wrote_it(tmp_path, target):
    source = """enum { kKindBits = 4 };
struct Header {
    float3 origin;
    uint kind : kKindBits;
    uint : 3;
    uint flags : 25, extra : 8;
    int offset : 12;
    uint : 0;
    ushort low : 5;
    ushort high : 11;
    ushort tail;
};
kernel void k(device const Header* h [[buffer(0)]], device int* o [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    Header a = h[i];
    a.kind += 14;
    o[7 * i] = int(a.kind);
    o[7 * i + 1] = int(a.flags);
    o[7 * i + 2] = int(h[i].extra);
    o[7 * i + 3] = a.offset;
    o[7 * i + 4] = int(h[i].high) * 100 + int(a.low);
    o[7 * i + 5] = int(h[i].tail);
    o[7 * i + 6] = int(sizeof(Header));
}
"""

    def header(kind, flags, extra, offset, low, high, tail):
        words = (
            kind | 5 << 4 | flags << 7,
            extra | (offset & 0xFFF) << 8 | 0xABC << 20,
        )
        return struct.pack("<4f2I2H4x", 1, 2, 3, 4, *words, low | high << 5, tail)

    data = header(3, 0x1ABCDEF, 200, -700, 9, 1025, 77)
    data += header(15, 1, 0, 2047, 31, 2047, 65535)
    written = _run(tmp_path, source, target, _words(data), ("i", [0] * 14), groups=2)[
        -1
    ]
    assert written[:7] == [1, 0x1ABCDEF, 200, -700, 102509, 77, 32]
    assert written[7:] == [13, 1, 0, 2047, 204731, 65535, 32]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_write_changes_its_own_bits(tmp_path, target):
    source = """template <int N> struct Packed { uint low : N; int high : 32 - N; };
kernel void k(device Packed<4>* p [[buffer(0)]], device int* o [[buffer(1)]]) {
    p[0].low = 17;
    p[0].high -= 3;
    p[0].low++;
    p[1].high = p[0].high * 2;
    o[0] = p[0].high;
    o[1] = int(p[1].low);
}
"""
    packed, written = _run(
        tmp_path, source, target, ("I", [100 << 4 | 5, 6]), ("i", [0, 0])
    )
    assert packed == [97 << 4 | 2, 194 << 4 | 6]
    assert written == [97, 6]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_operand_is_an_int(tmp_path, target):
    # [conv.prom]/5: an int holds every value of an unsigned bit-field that is narrower than 32 bits.
    source = """struct Pair { uint low : 4; uint high : 28; };
struct Word { uint all : 32; };
kernel void k(device const Pair* p [[buffer(0)]], device float* o [[buffer(1)]]) {
    auto less = p[0].low - 5;
    o[0] = float(less);
    o[1] = float(p[0].low - 5);
    o[2] = float(-p[0].low);
    o[3] = p[0].low > -1 ? 1.0f : 0.0f;
    o[4] = float((p[0].low - p[0].high) / 2);
    Word word = { 3u };
    o[5] = word.all - 4 > 0 ? 1.0f : 0.0f;
    o[6] = float(p[0].low == 2 ? -1 : p[0].low);
}
"""
    _read, written = _run(
        tmp_path, source, target, ("I", [9 << 4 | 2]), ("f", [0.0] * 7)
    )
    assert written == [-3.0, -3.0, -2.0, 1.0, -3.0, 1.0, -1.0]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_update_computes_with_an_int(tmp_path, target):
    source = """struct Packed { uint low : 5; uint high : 27; uint word : 32; };
kernel void k(device Packed* p [[buffer(0)]], constant int& n [[buffer(1)]], device int* o [[buffer(2)]]) {
    Packed a = p[0];
    a.low /= n;
    a.word /= n;
    p[0].low %= n;
    p[0].high /= 2;
    int i = 0;
    p[++i].high %= 4;
    o[0] = int(a.low);
    o[1] = int(a.word);
    o[2] = int(p[0].low);
    o[3] = int(p[0].high);
    o[4] = int(p[1].high) + 10 * i;
}
"""
    data = struct.pack("<4I", 30 | 9 << 5, 0xFFFFFFFE, 1 | 7 << 5, 0)
    buffers = _words(data), ("i", [-7]), ("i", [0] * 5)
    written = _run(tmp_path, source, target, *buffers)[-1]
    # 30 / -7 is -4, whose low five bits are 28. The word stays a uint: 0xFFFFFFFE / 0xFFFFFFF9 is 1.
    assert written == [28, 1, 2, 4, 13]


@pytest.mark.parametrize("target", NARROW_TARGETS)
def test_a_bool_shares_a_byte_with_its_neighbours(tmp_path, target):
    source = """struct Flags { bool on : 1; uchar mode : 3; bool last : 1; uint word; };
struct Switches { bool a : 1, b : 1; int level; };
kernel void k(constant Flags* f [[buffer(0)]], constant Switches* s [[buffer(1)]],
              device int* o [[buffer(2)]]) {
    Flags g = f[1];
    g.on = !g.on;
    g.mode = 9;
    o[0] = f[1].on ? 1 : 0;
    o[1] = f[1].mode;
    o[2] = f[1].last ? 1 : 0;
    o[3] = int(g.on) * 100 + g.mode * 10 + int(g.last);
    o[4] = int(f[1].word);
    o[5] = s[1].b && !s[1].a ? s[1].level : -1;
    o[6] = int(sizeof(Flags)) * 10 + int(sizeof(Switches));
}
"""
    flags = struct.pack("<B3xIB3xI", 0, 1, 1 | 6 << 1 | 1 << 4, 70)
    switches = struct.pack("<B3xiB3xi", 1, 5, 2, 6)
    written = _run(
        tmp_path, source, target, _words(flags), _words(switches), ("i", [0] * 7)
    )[-1]
    assert written == [1, 6, 1, 11, 70, 6, 88]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_local_structure_packs_its_initializer(tmp_path, target):
    source = """kernel void k(device int* o [[buffer(0)]]) {
    struct Local { uint a : 2, b : 30; } l = { 7u, 9u };
    o[0] = int(l.a);
    o[1] = int(l.b);
    o[2] = int(sizeof(Local));
}
"""
    assert _run(tmp_path, source, target, ("i", [0] * 3))[0] == [3, 9, 4]


@pytest.mark.parametrize("target", NARROW_TARGETS)
def test_enumerations_and_methods(tmp_path, target):
    source = """enum class Mode : uint { Off, Near = 5, Far };
enum Kind : uchar { kA, kB = 3 };
constant constexpr uint kModeBits = 4;
struct Item {
    Mode mode : kModeBits;
    uint rest : 32 - kModeBits;
    Kind kind : 2;
    bool on : 1;
    uint size() const { return rest * 2; }
    void turn(Mode m) { mode = m; on = !on; }
};
static_assert(sizeof(Item) == 8 && alignof(Item) == 4, "layout");
kernel void k(device const Item* items [[buffer(0)]], device int* o [[buffer(1)]]) {
    Item item = items[1];
    o[0] = item.mode == Mode::Near ? 1 : 0;
    o[1] = item.kind == kB ? 1 : 0;
    o[2] = int(item.size());
    item.turn(Mode::Far);
    switch (item.mode) {
    case Mode::Far: o[3] = item.on ? 1 : 2; break;
    default: o[3] = 0;
    }
    item.kind = kA;
    o[4] = int(item.kind) + int(item.rest);
}
"""
    items = struct.pack("<IB3xIB3x", 0, 0, 5 | 21 << 4, 3 | 1 << 2)
    written = _run(tmp_path, source, target, _words(items), ("i", [0] * 5))[-1]
    assert written == [1, 1, 42, 2, 21]


@pytest.mark.parametrize(
    "members",
    (
        "uint a : 4; ushort b : 4;",
        "uint a : 4; uchar behind;",
    ),
)
def test_members_that_share_a_unit_of_another_type_are_refused(tmp_path, members):
    path = tmp_path / "shared.metal"
    path.write_text(
        f"{HEADER}struct Shared {{ {members} }};\n"
        "kernel void k(device const Shared* s [[buffer(0)]], device int* o [[buffer(1)]]) { o[0] = int(s[0].a); }\n"
    )
    with pytest.raises(BitFieldUnsupportedError):
        crosstl.translate(str(path), backend="directx")
