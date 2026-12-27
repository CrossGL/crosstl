"""``alignas`` and ``__attribute__((aligned))`` on Metal structures and their members (MSL is C++14, [dcl.align])."""

import pytest

import crosstl
from crosstl.backend.Metal.alignment_specifiers import MetalAlignedMemberError
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser


def _translate(tmp_path, declaration, target, body="v[i].a += 1.0;"):
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        f"{declaration}\n"
        "kernel void run(device V* v [[buffer(0)]], uint i [[thread_position_in_grid]]) {"
        f" {body} }}\n",
        encoding="utf-8",
    )
    return crosstl.translate(str(path), target, format_output=False)


SIXTEEN_BYTES = [
    "struct __attribute__((aligned(16))) V { float a; };",
    "struct V { float a; } __attribute__((aligned(16)));",
    "struct __attribute__((aligned)) V { float a; };",
    "struct [[gnu::aligned(16)]] V { float a; };",
    "typedef struct { float a; } __attribute__((aligned(16))) V;",
    "typedef struct { float a; } V __attribute__((aligned(16)));",
    "struct V { alignas(16) float a; };",
    "struct V { __attribute__((aligned(16))) float a; };",
    "struct V { float a __attribute__((aligned(16))); };",
]


@pytest.mark.parametrize("declaration", SIXTEEN_BYTES)
def test_a_raised_alignment_rounds_the_stride(tmp_path, declaration):
    assert "struct alignas(16) V" in _translate(tmp_path, declaration, "metal")
    assert "uint padding0[3];" in _translate(tmp_path, declaration, "directx")


def test_an_alignment_that_moves_no_member_is_kept(tmp_path):
    source = "struct V { float2 a; alignas(8) float b; float c; };"
    metal = _translate(tmp_path, source, "metal", "v[i].b = v[i].c;")
    assert "struct alignas(8) V" in metal


@pytest.mark.parametrize(
    "declaration, reason",
    [
        ("struct V { float a; alignas(16) float b; };", "moves a member"),
        (
            "struct __attribute__((packed)) V { float a; alignas(4) float b; };",
            "also packed",
        ),
        ("struct V { alignas(3) float a; };", "power of two"),
    ],
)
def test_other_member_alignments_are_refused(tmp_path, declaration, reason):
    with pytest.raises(MetalAlignedMemberError, match=reason):
        _translate(tmp_path, declaration, "metal")


def test_an_unused_structure_is_not_refused(tmp_path):
    source = "struct V { float a; }; struct W { float a; alignas(16) float b; };"
    assert "struct V" in _translate(tmp_path, source, "metal")


def test_sizeof_counts_the_alignment(tmp_path):
    source = "struct V { alignas(16) float a; };"
    metal = _translate(tmp_path, source, "metal", "v[i].a = float(sizeof(V));")
    assert "float(16" in metal


def test_a_constant_block_keeps_its_member_alignments():
    source = "constant Block { alignas(16) float a; float b; };"
    program = MetalParser(MetalLexer(source).tokenize()).parse()
    first, second = program.constant[0].members
    assert first.alignas and not second.alignas
