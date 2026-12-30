"""The storage of unions without a name: its size, the offsets of its members, and what they share."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

BLOCK = """
struct Block {
    union { float d4[4]; half2 ds4[4]; half d2s6[8]; };
    int8_t qs[4 * 32];
};
__global__ void sizes(int* out) {
    out[0] = sizeof(Block);
    out[1] = alignof(Block);
    out[2] = offsetof(Block, ds4);
    out[3] = offsetof(Block, qs);
    out[4] = sizeof(Block) / sizeof(int);
}
"""

ADJACENT = """
struct Packet {
    char tag;
    union { int a; float b; };
    union { double c; char d[11]; };
    char tail;
};
__global__ void sizes(int* out) {
    out[0] = sizeof(Packet);
    out[1] = alignof(Packet);
    out[2] = offsetof(Packet, a);
    out[3] = offsetof(Packet, b);
    out[4] = offsetof(Packet, c);
    out[5] = offsetof(Packet, d);
    out[6] = offsetof(Packet, tail);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    "source,expected",
    [(BLOCK, [144, 4, 0, 16, 36]), (ADJACENT, [32, 8, 4, 4, 8, 8, 24])],
)
def test_anonymous_union_queries(tmp_path, source, expected, suffix, target):
    (result,) = kernel_values(
        tmp_path, source, target, [("i", [-1] * len(expected))], 1, suffix=suffix
    )
    assert list(result) == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
@pytest.mark.parametrize(
    "use",
    [
        "U value; value.bits = 7; out[1] = value.bits;",
        "U values[2]; values[1].bits = 7; out[1] = values[1].bits;",
        "U value; value.f = 1.0f; out[1] = value.bits - 0x3f800000 + 7;",
    ],
)
def test_overlapping_members_share_their_bits(tmp_path, use, target, suffix):
    source = (
        "struct U { union { float f; unsigned bits; }; };\n"
        "__global__ void k(int* out) { out[0] = sizeof(U); " + use + " }"
    )
    buffers = [("i", [-1, -1])]
    (out,) = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert out == [4, 7]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "decl",
    [
        "struct U { union { float f; unsigned u; }; };",
        "struct U { union { float f; unsigned u; }; }; typedef U Alias;",
        "struct U { union { float f; unsigned u; }; }; struct Container { U item; };",
    ],
)
def test_interface_keeps_the_union_declaration(tmp_path, decl, suffix):
    path = tmp_path / f"argument{suffix}"
    name = "Container" if "Container" in decl else "Alias" if "Alias" in decl else "U"
    path.write_text(
        decl
        + "\n__global__ void k(int* out, "
        + name
        + "* items) { out[0] = sizeof(U); }"
    )
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "struct U {" in code
    assert "union_layout" in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "body, size",
    [
        ("union __attribute__((aligned(16))) { float x; int y; };", 16),
        ("union { int x; struct { float f; int z; }; };", 8),
        ("union { int x; float y; }; int* pointer;", 16),
        ("union { int x; float y; }; int& reference;", 16),
    ],
)
def test_sizes_that_the_compiler_gives(tmp_path, body, size, suffix):
    source = (
        "struct U {" + body + "}; __global__ void k(int* out) { out[0] = sizeof(U); }"
    )
    (out,) = kernel_values(tmp_path, source, "vulkan", [("i", [0])], 1, suffix=suffix)
    assert out == [size]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_independent_declarations_and_offsets(tmp_path, suffix):
    source = BLOCK.split("__global__")[0] + ADJACENT.split("__global__")[0] + """
    __global__ void k(int* out) {
        out[0] = sizeof(Block) + sizeof(Packet);
        out[1] = offsetof(Packet, tail) - offsetof(Block, qs);
    }
    """
    (values,) = kernel_values(
        tmp_path, source, "vulkan", [("i", [-1, -1])], 1, suffix=suffix
    )
    assert list(values) == [176, 8]
