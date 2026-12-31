"""Metal classifies the mapped type, including changes to aliases."""

import pytest

from crosstl.translator.ast import MatrixType, PrimitiveType
from crosstl.translator.codegen.metal_codegen import MetalCodeGen


def test_matrix_value_types_match_complete_mapped_shapes():
    generator = MetalCodeGen()
    for component in ("float", "half", "double"):
        for columns in (2, 3, 4):
            for rows in (2, 3, 4):
                name = f"{component}{columns}x{rows}"
                assert generator.is_matrix_value_type(name), name
                assert not generator.is_matrix_value_type(f"{name}[2]")
    node = MatrixType(PrimitiveType("float"), rows=2, cols=3)
    assert generator.type_name_string(node) == "float3x2"
    assert generator.is_matrix_value_type(node)


def test_string_subclasses_can_carry_type_metadata():
    class Spelling(str):
        name = "half2x4"

    generator = MetalCodeGen()
    named = Spelling("Other")
    assert generator.type_name_string(named) == "half2x4"
    assert generator.is_matrix_value_type(named)


@pytest.mark.parametrize(
    "other", ["int3x3", "float2", "float2x1", "float4x5", "half2x2[]", "half3x2x3"]
)
def test_rebound_names_do_not_reuse_a_previous_matrix_classification(other):
    generator = MetalCodeGen()
    generator.type_mapping["Shape"] = "half2x3"
    assert generator.is_matrix_value_type("Shape")
    generator.type_mapping["Shape"] = other
    assert not generator.is_matrix_value_type("Shape")
