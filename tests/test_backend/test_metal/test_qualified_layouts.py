"""The qualifier on a Metal layout operand selects a declaration, even after shadowing."""

import pytest

from crosstl.backend.Metal.crossgl_codegen.support import MetalSizeofResolutionError
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser
from tests.kernel_value_helpers import kernel_values


def _source(declarations, body, local=""):
    return f"""
#include <metal_stdlib>
using namespace metal;
{declarations}
namespace box {{
    {local}
    inline float pick() {{
        {body}
    }}
}}
kernel void probe(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {{
    out[i] = box::pick();
}}
"""


def _render(source, converter=None):
    program = MetalParser(MetalLexer(source).tokenize()).parse()
    if converter is None:
        converter = MetalToCrossGLConverter()
    return converter.generate(program)


_SHADOW = _source(
    "namespace base { using Word = uint; }",
    """
    float a = float(sizeof(::base::Word));
    float b = float(alignof(::base::Word));
    float c = float(sizeof(base::Word));
    float d = float(alignof(base::Word));
    return 1000 * a + 100 * b + 10 * c + d;
    """,
    "namespace base { using Word = ushort; }",
)


def test_global_and_relative_qualifiers_select_different_aliases():
    code = _render(_SHADOW)
    for name, width in zip("abcd", (4, 4, 2, 2)):
        assert f"float {name} = float({width});" in code


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_layouts_use_the_width_of_each_declaration(tmp_path, target):
    (values,) = kernel_values(tmp_path, _SHADOW, target, [("f", [-1.0, 17.0])], 1)
    assert values == [4422.0, 17.0]


@pytest.mark.parametrize(
    "declaration",
    ["using Word = uint;", "struct Word { uint n; };", "enum class Word : uint { a };"],
)
@pytest.mark.parametrize("shadow", ["using Word = ushort;", "ushort Word = 1;"])
def test_a_local_name_cannot_change_the_width_of_a_global_type(declaration, shadow):
    code = _render(_source(declaration, shadow + "return float(sizeof(::Word));"))
    assert "return float(4);" in code


@pytest.mark.parametrize(
    "declaration,size,alignment",
    [
        ("typedef ushort Word[2][3];", 12, 2),
        ("struct Word { ushort first; uint a[2]; };", 12, 4),
        ("struct Child { uint x; }; struct Word { Child child; };", 4, 4),
        ("enum class Word : ushort { first };", 2, 2),
    ],
)
def test_qualified_layout_retains_extents_and_the_declaration_scope(
    declaration, size, alignment
):
    code = _render(
        _source(
            f"namespace outer {{ {declaration} }}",
            """
            using Child = ushort;
            float size = float(sizeof(::outer::Word));
            return float(alignof(outer::Word)) + size;
            """,
        )
    )
    assert f"float size = float({size});" in code
    assert f"return float({alignment}) + size;" in code


@pytest.mark.parametrize("directive", ["using namespace outer;", "using outer::Word;"])
def test_global_lookup_sees_global_imports_but_not_a_function_import(directive):
    code = _render(
        _source(
            "namespace outer { struct Word { uint x; }; }" + directive,
            "using namespace inner; return float(sizeof(::Word));",
            "namespace inner { using Word = ushort; }",
        )
    )
    assert "return float(4);" in code


def test_a_missing_member_is_not_found_in_an_outer_namespace():
    code = _render(
        _source(
            "namespace src { struct Word { uint n; }; }",
            "return float(sizeof(src::Word));",
            "namespace src { using Other = ushort; }",
        )
    )
    assert "metal_sizeof(src::Word)" in code


def test_a_qualified_pointer_remains_unsupported_and_the_converter_is_reusable():
    converter = MetalToCrossGLConverter()
    source = _source(
        "namespace base { using Word = uint*; }",
        "using Word = ushort; return float(sizeof(::base::Word));",
    )
    with pytest.raises(MetalSizeofResolutionError, match="pointer and reference"):
        _render(source, converter)
    assert "float a = float(4);" in _render(_SHADOW, converter)


def test_an_alias_target_is_bound_before_a_local_name_shadows_it():
    code = _render(
        _source(
            "namespace src { struct Word { uint n; }; using Saved = Word; }",
            "using Word = ushort; return float(sizeof(::src::Saved));",
        )
    )
    assert "return float(4);" in code


@pytest.mark.parametrize("operand", ["::missing::Word", "(::outer::Word)"])
def test_unknown_or_parenthesized_type_is_not_folded_to_a_size(operand):
    code = _render(
        _source(
            "namespace outer { struct Word { uint x; }; }",
            f"using Word = ushort; return float(sizeof({operand}));",
        )
    )
    assert "metal_sizeof(" in code


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_an_object_keeps_its_type_across_a_local_type_alias_and_block(tmp_path, target):
    source = _source(
        "using Word = uint; constant constexpr Word token = 17u;",
        """
        using Word = uchar;
        float a = float(sizeof(token));
        float b = 0, c = 0;
        {
            Word token = 3;
            b = float(sizeof(token));
            c = float(sizeof(::token));
        }
        return 1000 * a + 100 * b + 10 * c + float(sizeof(token));
        """,
    )
    (values,) = kernel_values(tmp_path, source, target, [("f", [-1.0, 17.0])], 1)
    assert values == [4144.0, 17.0]


@pytest.mark.parametrize(
    "declarations, expected",
    [
        ("using Word = uint; constant constexpr Word item[2] = {1u, 2u};", 8),
        ("enum class Word : ushort { a }; constant constexpr Word item = Word::a;", 2),
        ("struct Word { uint x; }; constant constexpr Word item = {7u};", 4),
    ],
)
def test_a_qualified_global_has_its_namespaces_type(declarations, expected):
    code = _render(
        _source(
            "namespace source {" + declarations + "}",
            "using Word = uchar; Word item = 2; return float(sizeof(::source::item));",
        )
    )
    assert f"return float({expected});" in code


def test_global_object_declarations_are_replaced_for_each_program():
    converter = MetalToCrossGLConverter()
    for width, expected in [("uint", 4), ("ushort", 2)]:
        source = _source(
            f"using Word = {width}; constant constexpr Word token = 1;",
            "using Word = uchar; return float(sizeof(::token));",
        )
        assert f"return float({expected});" in _render(source, converter)
    local = _source("", "uchar token = 1; return float(sizeof(token));")
    assert "return float(1);" in _render(local, converter)
