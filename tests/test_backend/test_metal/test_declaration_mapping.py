"""One buffer decision per declaration, even when binding the same variable in a different scope."""

import pytest

from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalStageEntryArrayResourceError,
)
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser


def parameter(source):
    tokens = MetalLexer(f"kernel void k({source}) {{}}").tokenize()
    return MetalParser(tokens).parse().functions[0].params[0]


@pytest.mark.parametrize(
    "declaration, ordinary, resource",
    [
        ("device const float *p", "const device float* p", "StructuredBuffer<float> p"),
        (
            "constant float *p",
            "constant float* p",
            "StructuredBuffer<float> p @constant",
        ),
        ("device const float p[4]", "device float[4] p", "StructuredBuffer<float> p"),
        ("device float* const p", "device float* p", "RWStructuredBuffer<float> p"),
        ("constant float &p", "constant float& p", "constant float& p"),
    ],
)
def test_resource_mapping_is_local_to_one_declaration(
    monkeypatch, declaration, ordinary, resource
):
    converter = MetalToCrossGLConverter()
    var = parameter(declaration)
    original = converter.structured_buffer_pointer_type
    queries = []

    def record(variable):
        queries.append(variable)
        return original(variable)

    monkeypatch.setattr(converter, "structured_buffer_pointer_type", record)
    assert converter.format_decl(var, declare_name=False) == ordinary
    converter.current_stage_entry_resource_parameter_ids.add(id(var))
    assert converter.format_decl(var, declare_name=False) == resource
    converter.current_stage_entry_resource_parameter_ids.clear()
    assert converter.format_decl(var, declare_name=False) == ordinary
    assert queries == [var, var, var]


def test_store_through_a_const_cast_changes_the_same_resource_to_writable():
    converter = MetalToCrossGLConverter()
    var = parameter("device const float *p [[buffer(0)]]")
    assert converter.format_decl(var, declare_name=False) == "StructuredBuffer<float> p"
    var.metal_storage_written = True
    assert (
        converter.format_decl(var, declare_name=False) == "RWStructuredBuffer<float> p"
    )


def test_comparison_sampler_uses_the_declaration_identity():
    converter = MetalToCrossGLConverter()
    var = parameter("sampler s")
    converter.comparison_sampler_ids.add(id(var))
    assert converter.map_variable_type_by_declaration(var) == "sampler"
    assert converter.map_variable_type(var) == "comparison_sampler"
    assert converter.format_decl(var, declare_name=False) == "comparison_sampler s"
    assert (
        converter.format_decl(parameter("sampler s"), declare_name=False) == "sampler s"
    )


def test_multidimensional_parameter_array_remains_a_typed_refusal():
    converter = MetalToCrossGLConverter()
    var = parameter("device float p[2][3]")
    converter.current_stage_entry_resource_parameter_ids.add(id(var))
    with pytest.raises(MetalStageEntryArrayResourceError, match="multidimensional"):
        converter.format_decl(var, declare_name=False)
