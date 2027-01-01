"""Metal overload queries must resolve the current spelling before testing its shape."""

import pytest

from crosstl.backend.Metal.crossgl_codegen import declaration_types, source_overloads
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter


def test_plain_scalar_needs_no_identifier_array_or_vector_pattern(monkeypatch):
    converter = MetalToCrossGLConverter()

    class UnexpectedPattern:
        @staticmethod
        def fullmatch(*args):
            pytest.fail(f"Unexpected pattern match on a plain scalar {args}")

    monkeypatch.setattr(source_overloads, "_PLAIN_TYPE_NAME", UnexpectedPattern)
    monkeypatch.setattr(source_overloads, "re", UnexpectedPattern)
    monkeypatch.setattr(declaration_types, "re", UnexpectedPattern)
    assert converter.metal_source_overload_type_descriptor(" uint ") == (
        "scalar",
        "integer",
        False,
        32,
    )


def test_word_characters_and_identifier_starts_keep_their_metal_rules(monkeypatch):
    converter = MetalToCrossGLConverter()
    monkeypatch.setattr(converter, "resolve_local_type_aliases", lambda _: "int")
    value = converter.metal_source_overload_value_type
    assert value("_T9") == "_T9"
    assert value("T²") == "T²"
    assert value("é") == "int"
    assert value("7T") == "int"
    assert value("auto") is None


def test_vector_shape_uses_the_current_template_binding():
    converter = MetalToCrossGLConverter()
    parts = converter.metal_vector_component_parts
    assert parts("T") is None
    converter.template_type_bindings.append({"T": "float3"})
    assert parts("T") == ("float", 3, "3")
    converter.template_type_bindings.append({"T": "vec<ushort, 8>"})
    assert parts("T") == ("ushort", 8, "8")
    converter.template_type_bindings.pop()
    assert parts("T") == ("float", 3, "3")
    assert parts("device metal::float4&") == ("float", 4, "4")
    assert parts("packed_ushort2") == ("ushort", 2, "2")
    assert parts("float34") is None
    assert parts("float3*") is None


def test_nested_array_and_pointer_shape_preserves_the_float_format():
    converter = MetalToCrossGLConverter()
    spelling = "device bfloat2 * [3][5]"
    assert converter.metal_source_overload_type_descriptor(spelling) == (
        "pointer",
        3,
        ("vector", 2, ("scalar", "floating", True, 16)),
    )
    assert converter.metal_source_overload_type_identity(spelling) == (
        "pointer",
        3,
        ("vector", 2, ("scalar", "bfloat", True, 16)),
    )
    assert converter.metal_source_overload_type_identity("int[3") == ("object", "int[3")
