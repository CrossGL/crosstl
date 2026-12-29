"""Measure anonymous union storage without turning overlapping fields into separate ones."""

import pytest

import crosstl
from crosstl.backend.import_refusals import CudaImportRefused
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


@pytest.mark.parametrize(
    "use",
    [
        "U value; value.bits = 7; out[1] = value.bits;",
        "U values[2]; values[1].bits = 3; out[1] = values[1].bits;",
    ],
)
def test_live_overlap_is_still_refused(tmp_path, use):
    path = tmp_path / "live.cu"
    path.write_text(
        "struct U { union { float f; unsigned bits; }; };\n"
        "__global__ void k(int* out) { out[0] = sizeof(U); " + use + " }"
    )
    with pytest.raises(CudaImportRefused, match="anonymous union"):
        crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize(
    "decl",
    [
        "struct U { union { float f; unsigned u; }; };",
        "struct U { union { float f; unsigned u; }; }; typedef U Alias;",
        "struct U { union { float f; unsigned u; }; }; struct Container { U item; };",
    ],
)
def test_interface_keeps_the_union_declaration(tmp_path, decl):
    path = tmp_path / "argument.cu"
    name = "Container" if "Container" in decl else "Alias" if "Alias" in decl else "U"
    path.write_text(
        decl
        + "\n__global__ void k(int* out, "
        + name
        + "* items) { out[0] = sizeof(U); }"
    )
    with pytest.raises(CudaImportRefused, match="anonymous union"):
        crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize(
    "body",
    [
        "union __align__(16) { float x; int y; };",
        "union { int x; struct { float f; int z; }; };",
        "union { unsigned a:3; float f; };",
        "union { int x; float y; }; int& ref;",
    ],
)
def test_unproved_layout_stays_a_query(body):
    from crosstl.backend.CUDA.CudaLexer import CudaLexer
    from crosstl.backend.CUDA.CudaParser import CudaParser
    from crosstl.backend.CUDA.record_sizes import fold_record_sizes
    from crosstl.backend.CUDA.template_instances import TypeReader

    source = (
        "struct U {" + body + "}; __global__ void k(int* out) { out[0] = sizeof(U); }"
    )
    program = CudaParser(CudaLexer(source).tokenize()).parse()
    fold_record_sizes(program, TypeReader(program))
    assert [record.name for record in program.structs] == ["U"]
    assert "sizeof" in str(program.kernels[0].body)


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
