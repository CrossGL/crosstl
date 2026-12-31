"""A Metal entry keeps whole type names from each part of a declaration."""

import pytest

import crosstl
from crosstl.translator.ast import StructNode, VariableNode
from crosstl.translator.codegen.metal_codegen import MetalCodeGen


@pytest.mark.parametrize(
    "text, expected",
    [
        ("device Tile32*[4]", {"Tile32"}),
        ("Box<Tile, Tile_3>", {"Box", "Tile", "Tile_3"}),
        ("32Tile 9Tile32 Tile_3a _Tile", set()),
        ("ns::Tile32", {"ns::Tile32", "Tile32"}),
        ("ns::Tile320", set()),
        ("μTile32λ", {"Tile32"}),
        ("Tileλ", {"Tile", "Tileλ"}),
        ("Tileλ1", {"Tile"}),
    ],
)
def test_type_names_keep_ascii_word_boundaries(text, expected):
    names = {"Tile", "Tile32", "Tile_3", "ns::Tile32", "Box", "Tileλ"}
    generator = MetalCodeGen()
    for node in (
        VariableNode("item", text),
        StructNode("Child", [], inheritance=[text]),
    ):
        assert generator.entry_struct_references(node, names, {}) == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_selecting_one_kernel_retains_its_nested_structures(tmp_path, suffix):
    path = tmp_path / ("tiles" + suffix)
    path.write_text("""
        struct Tile { int unused; };
        struct Tile32 { int x; };
        struct Block { Tile32 cell; };
        __device__ int read_cell(Block b) { return b.cell.x; }
        __global__ void selected(int *out) {
            Block b;
            b.cell.x = 17;
            out[threadIdx.x] = read_cell(b);
        }
        __global__ void other(int *out) {
            Tile b;
            b.unused = 23;
            out[threadIdx.x] = b.unused;
        }
    """)
    source = crosstl.translate(
        str(path),
        backend="metal",
        entry_point="selected",
        format_output=False,
        source_options={"threadgroup_size": (32, 1, 1)},
    )
    assert source.count("kernel void") == 1
    assert "struct Tile32 " in source
    assert "struct Block " in source
    assert "struct Tile " not in source
    assert "unused" not in source
    assert "read_cell(b)" in source
