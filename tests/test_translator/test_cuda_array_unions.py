"""Anonymous array unions must use shared storage in their enclosing CUDA record."""

import pytest

import crosstl
from crosstl.backend.CUDA.buffer_layout_import import KernelBufferLayoutError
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
    assert "union cgl_Block_union" in code
    assert "sizeof(cgl_Block_union) == 16 && alignof(cgl_Block_union) == 4" in code
    assert "x[i].cgl_union.h[(i & 7u)] = value;" in code
    assert "x->cgl_union.d[(i & 3u)] = value;" in code
    assert "x[0].cgl_union.ds[0] = __floats2half2_rn(value, 2.0f);" in code
    assert "x[0].data[0] = 3;" in code


def test_typed_buffer_still_requires_a_supported_stride(tmp_path):
    source = TILE + """
    __global__ void encode(Block *x) { x[0].d[0] = 1.0f; }
    """
    with pytest.raises(
        KernelBufferLayoutError, match="union whose size is not its alignment"
    ):
        _translate(tmp_path, source)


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
    assert "sizeof(cgl_Block_union) == 4 && alignof(cgl_Block_union) == 4" in code
    assert "p->cgl_union.raw = out[0];" in code
    assert "p[0].cgl_union.halves[0] = 13175u;" in code
    assert "out[0] = p->cgl_union.raw;" in code
    assert "out[1] = p[0].tail;" in code


def test_identifiers_and_unrelated_fields_are_unchanged(tmp_path):
    code = _translate(
        tmp_path,
        WORD + """
    struct Other { unsigned raw; };
    __global__ void encode(unsigned *x) {
        Block b;
        Other cgl_union;
        unsigned cgl_Block_union = 3u;
        b.raw = x[0];
        cgl_union.raw = x[1];
        b.halves[0] = cgl_Block_union;
        x[0] = b.raw;
        x[1] = cgl_union.raw;
    }
    """,
    )
    assert "cgl_Block_union_ cgl_union_;" in code
    assert "b.cgl_union_.halves[0] = cgl_Block_union;" in code
    assert "x[0] = b.cgl_union_.raw;" in code
    assert "x[1] = cgl_union.raw;" in code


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
    "record, body",
    [
        (WORD, "Block b = {0}; b.raw = 1;"),
        (WORD, "Block b; b.raw = 1; auto pointer = &Block::raw;"),
        (WORD + "struct Derived : Block {};", "Block b; b.raw = 1;"),
        (WORD, "Block b; b.raw = 1; { Block b; b.raw = 2; }"),
        (WORD, "Block *p = (Block*)out; p->raw = 3; (*p).raw = 2;"),
        (WORD, "Block b; out[0] = b.tail;"),
        (WORD + "typedef Block Alias;", "Alias b; b.raw = 1;"),
        (WORD + "struct Outer { Block b; };", "Block b; b.raw = 1;"),
        (WORD + "__device__ Block global;", "global.raw = 3;"),
        (WORD.replace("bytes[4]", "bytes[3]"), "Block b; b.raw = 3;"),
        (WORD.replace("bytes[4]", "bytes[2][2]"), "Block b; b.raw = 3;"),
        (
            WORD.replace("int tail;", "union { int tail; unsigned other; };"),
            "Block b; b.raw = 3;",
        ),
        (WORD.replace("unsigned raw;", "unsigned raw : 3;"), "Block b; b.raw = 3;"),
        (
            WORD.replace("unsigned raw;", "volatile unsigned raw;"),
            "Block b; b.raw = 3;",
        ),
    ],
)
def test_unsupported_overlay_stays_refused(tmp_path, record, body):
    with pytest.raises(CudaImportRefused, match="anonymous union"):
        _translate(
            tmp_path, record + "__global__ void test(unsigned *out) {" + body + "}"
        )
