"""Anonymous array unions must use shared storage in their enclosing CUDA record."""

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused
from tests.kernel_value_helpers import kernel_values

TILE = """
#include <cuda_fp16.h>
struct Block {
    unsigned before;
    union { float d[4]; half2 ds[4]; half h[8]; };
    signed char data[128];
};
"""

WORD = """
struct Block {
    union { unsigned raw; unsigned short halves[2]; unsigned char bytes[4]; };
    int tail;
};
"""


def _translate(tmp_path, source, target="cgl"):
    path = tmp_path / "layer.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_half_array_views_stay_at_one_offset(tmp_path):
    source = TILE + """
    __global__ void encode(void *destination, unsigned i, float value) {
        Block *x = (Block *) destination;
        x[i].h[i&7u] = value;
        x->d[i&3u] = value;
        x[0].ds[0] = make_half2(value, 2.0f);
        x[0].before = sizeof(Block);
        x[0].data[0] = 3;
    }
    """
    hub = _translate(tmp_path, source)
    assert "@union_layout(16, 4, little_endian, cuda)" in hub
    assert "@union_member_layout(0, 16, 4) array<f32, 4> d;" in hub
    assert "@union_member_layout(0, 16, 4) array<vec2<f16>, 4> ds;" in hub
    assert "@union_member_layout(0, 16, 2) array<f16, 8> h;" in hub
    assert "x[0].before = 148;" in hub
    path = tmp_path / "layer.cgl"
    path.write_text(hub)
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    assert "union Block_cgl_union0_type" in code
    assert (
        "sizeof(Block_cgl_union0_type) == 16 && alignof(Block_cgl_union0_type) == 4"
        in code
    )
    assert "x[i].cgl_union0.h[(i & 7u)] = value;" in code
    assert "x->cgl_union0.d[(i & 3u)] = value;" in code
    assert "x[0].cgl_union0.ds[0] = __floats2half2_rn(value, 2.0f);" in code
    assert "x[0].data[0] = 3;" in code


def test_buffers_of_long_overlays_keep_their_stride(tmp_path):
    source = TILE.replace("signed char data[128];", "int data[2];") + """
    __global__ void encode(Block *x) {
        x[1].d[0] = 1.0f;
        x[1].h[7] = 2.0f;
        x[1].data[1] = x[1].before + sizeof(Block);
    }
    """
    (result,) = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("I", [5] * 14)],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(result) == [*[5] * 8, 0x3F800000, 5, 5, 0x40000005, 5, 33]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_preserve_word_and_subword_access_on_a_buffer(tmp_path, target):
    code = _translate(
        tmp_path,
        WORD + """
    __global__ void layer(Block *p, unsigned *out) {
        p->raw = out[0];
        p[0].halves[0] = 0x3377u;
        out[0] = p->raw;
        out[1] = p[0].tail;
    }
    """,
        target,
    )
    assert (
        "sizeof(Block_cgl_union0_type) == 4 && alignof(Block_cgl_union0_type) == 4"
        in code
    )
    assert "p->cgl_union0.raw = out[0];" in code
    assert "p[0].cgl_union0.halves[0] = 13175u;" in code
    assert "out[0] = p->cgl_union0.raw;" in code
    assert "out[1] = p[0].tail;" in code


def test_identifiers_and_unrelated_fields_are_unchanged(tmp_path):
    code = _translate(
        tmp_path,
        WORD + """
    struct Other { unsigned raw; };
    __global__ void encode(unsigned *x) {
        Block b;
        Other cgl_union0;
        unsigned cgl_union0_type = 3u;
        b.raw = x[0];
        cgl_union0.raw = x[1];
        b.halves[0] = cgl_union0_type;
        x[0] = b.raw;
        x[1] = cgl_union0.raw;
    }
    """,
    )
    assert "Block_cgl_union0__type cgl_union0_;" in code
    assert "b.cgl_union0_.halves[0] = cgl_union0_type;" in code
    assert "x[0] = b.cgl_union0_.raw;" in code
    assert "x[1] = cgl_union0.raw;" in code


def test_word_views_share_storage_and_leave_the_following_member_intact(tmp_path):
    source = """
    struct Block { union { unsigned raw; float value; unsigned char bytes[4]; }; int tail; };
    __global__ void layer(unsigned *out) {
        Block b;
        b.raw = out[0];
        b.tail = out[1];
        b.value = b.value + 1.0f;
        out[0] = b.raw;
        out[1] = b.tail;
    }
    """
    (result,) = kernel_values(
        tmp_path,
        source,
        "vulkan",
        [("I", [0x3F800000, 77, 99])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert list(result) == [0x40000000, 77, 99]


@pytest.mark.parametrize(
    "record, body, expected",
    [
        (WORD, "Block b = {0}; b.halves[1] = 1; out[0] = b.raw + b.tail;", 0x10000),
        (
            WORD + "struct Derived : Block {};",
            "Derived b; b.raw = 0x20001; out[0] = b.halves[1];",
            2,
        ),
        (
            WORD,
            "Block b; b.raw = 7; { Block b; b.raw = 2; } out[0] = b.bytes[0];",
            7,
        ),
        (WORD, "Block *p = (Block*)out; p->raw = 3; (*p).halves[1] = 2;", 0x20003),
        (
            WORD + "typedef Block Alias;",
            "Alias b; b.raw = 0x10203; out[0] = b.bytes[1];",
            2,
        ),
        (
            WORD + "struct Outer { int a; Block b; };",
            "Outer o; o.b.raw = 0x50000; out[0] = o.b.halves[1];",
            5,
        ),
        (
            WORD.replace("int tail;", "union { int tail; unsigned other; };"),
            "Block b; b.raw = 1; b.tail = -1; out[0] = b.other + b.raw;",
            0,
        ),
        (
            WORD.replace("unsigned raw;", "volatile unsigned raw;"),
            "Block b; b.raw = 0x30000; out[0] = b.halves[1];",
            3,
        ),
        (WORD, "out[0] = sizeof(Block::halves) + 16 * offsetof(Block, tail);", 68),
        (WORD, "decltype(Block::raw) x = -1; out[0] = x >> 28;", 15),
        (WORD, "decltype(Block::tail) x = 3000000000u; out[0] = x >> 31;", 0xFFFFFFFF),
    ],
)
def test_overlays_share_their_storage_in_every_use(tmp_path, record, body, expected):
    (result,) = kernel_values(
        tmp_path,
        "#include <cstddef>\n"
        + record
        + "__global__ void test(unsigned *out) {"
        + body
        + "}",
        "vulkan",
        [("I", [9, 9])],
        1,
        suffix=".cu",
        source_options={"threadgroup_size": [1, 1, 1]},
    )
    assert result[0] == expected


@pytest.mark.parametrize(
    "record, body, reason",
    [
        (WORD, "Block b; b.raw = 1; auto pointer = &Block::raw;", "unnamed union"),
        (
            WORD.replace("unsigned raw;", "unsigned raw : 3;"),
            "Block b; b.raw = 3;",
            "bit-field width",
        ),
    ],
)
def test_unsupported_overlay_stays_refused(tmp_path, record, body, reason):
    with pytest.raises(CudaImportRefused, match=reason):
        _translate(
            tmp_path, record + "__global__ void test(unsigned *out) {" + body + "}"
        )


@pytest.mark.parametrize("extent", ["[3]", "[2][2]"])
def test_an_overlay_without_a_word_layout_is_refused_by_the_target(tmp_path, extent):
    source = WORD.replace("bytes[4]", "bytes" + extent) + """
    __global__ void test(unsigned *out) { Block b; b.raw = 3; out[0] = b.halves[0]; }
    """
    assert "cgl_union0.raw = 3" in _translate(tmp_path, source, "cuda")
    with pytest.raises(ValueError, match="cannot preserve union"):
        _translate(tmp_path, source, "vulkan")
