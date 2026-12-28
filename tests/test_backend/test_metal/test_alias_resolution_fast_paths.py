"""Alias resolution must give the same answers when the plain-name fast paths are taken."""

import pytest

from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalScalarAliasResolutionError,
)
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser


def convert(code: str) -> str:
    ast = MetalParser(MetalLexer(code).tokenize()).parse()
    return MetalToCrossGLConverter().generate(ast)


def test_plain_type_names_are_returned_unchanged():
    converter = MetalToCrossGLConverter()

    assert converter.materialize_alias_template_type("  float4 ") == "float4"
    assert converter.materialize_alias_template_type("device float*") == (
        "device float*"
    )
    assert converter.materialize_alias_template_type("") == ""
    assert converter.materialize_alias_template_type(None) == ""
    assert converter.scalar_alias_binding("float") is None
    assert converter.scalar_alias_binding("metal::float") is None


def test_namespace_qualified_scalar_alias_still_resolves():
    crossgl = convert("""
        namespace precision {
        typedef float real;
        }

        kernel void scale(device precision::real* values [[buffer(0)]],
                          uint gid [[thread_position_in_grid]]) {
            precision::real factor = precision::real(2.0f);
            values[gid] = values[gid] * factor;
        }
        """)

    assert "float factor = float(2.0f);" in crossgl
    assert "precision::real" not in crossgl


def test_alias_template_instance_still_resolves():
    crossgl = convert("""
        template <typename T>
        using Pair = vec<T, 2>;

        kernel void fill(device float2* values [[buffer(0)]],
                         uint gid [[thread_position_in_grid]]) {
            Pair<float> value = values[gid];
            values[gid] = value * 2.0f;
        }
        """)

    assert "Pair" not in crossgl
    assert "vec2 value = " in crossgl


def test_direct_alias_precedes_imports_and_later_directives_do_not_leak(monkeypatch):
    source = """
        namespace Left { typedef int Value; }
        namespace Right { typedef float Value; }
        namespace Inner {
            using namespace Right;
            typedef uint Value;
            void own() {}
        }
        using namespace Left;
        void first() {}
        using namespace Right;
        void both() {}
    """
    ast = MetalParser(MetalLexer(source, preprocess=False).tokenize()).parse()
    own, first, both = ast.functions
    converter = MetalToCrossGLConverter()
    converter.prepare_alias_template_resolution(ast, ast.typedefs)

    def unexpected(*args):
        raise AssertionError("searched an imported namespace after a direct match")

    converter.current_type_resolution_context = own
    with monkeypatch.context() as patch:
        patch.setattr(converter, "visible_using_namespace_targets", unexpected)
        assert converter.resolve_type_alias("Value * &") == "uint*&"
    converter.current_type_resolution_context = first
    assert converter.resolve_type_alias("Value * &") == "int*&"
    before = converter.alias_lookup_name_tiers("Value")
    converter.current_type_resolution_context = both
    assert before == [["Value"], ["Left::Value"]]
    assert converter.alias_lookup_name_tiers("Value") == [
        ["Value"],
        ["Left::Value", "Right::Value"],
    ]
    with pytest.raises(MetalScalarAliasResolutionError, match="ambiguous"):
        converter.resolve_type_alias("Value * &")
    assert converter.resolve_type_alias("::Right::Value * &") == "float*&"
    converter.current_type_resolution_context = first
    assert converter.resolve_type_alias("Value * &") == "int*&"
