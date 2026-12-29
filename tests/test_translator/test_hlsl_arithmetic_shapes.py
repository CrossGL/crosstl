"""DirectX classifies numeric scalar and vector spellings after type mapping."""

import pytest

from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.directx_values import DirectXContextualConversionError


@pytest.mark.parametrize(
    "name", ["uint1", "int44", "float5", "float3x2", "uint64_t2x2"]
)
def test_arithmetic_shape_requires_an_exact_scalar_or_one_lane_suffix(name):
    generator = HLSLCodeGen()
    assert generator.hlsl_integer_arithmetic_type_info(name) is None
    assert generator.hlsl_floating_arithmetic_type_info(name) is None


def test_arithmetic_shape_follows_the_current_alias_and_native_storage():
    generator = HLSLCodeGen()
    generator.hlsl_type_aliases = {"Payload": "min12int3"}
    integer = generator.hlsl_integer_arithmetic_type_info("Payload")
    assert integer["minimum_precision"] and integer["width"] == 3
    generator.hlsl_type_aliases["Payload"] = "half2"
    half = generator.hlsl_floating_arithmetic_type_info("Payload")
    assert half["native_16_bit"] and half["mapped_type"] == "float16_t2"
    assert generator.requires_hlsl_native_16_bit_types
    generator.widen_native_float16 = True
    widened = generator.hlsl_floating_arithmetic_type_info("Payload")
    assert not widened["native_16_bit"] and widened["mapped_type"] == "float2"


@pytest.mark.parametrize("side", ["left", "right"])
def test_mixed_arithmetic_checks_vector_compatibility_in_both_orders(side):
    generator = HLSLCodeGen()

    def contract(integer):
        pair = (integer, "float2") if side == "left" else ("float2", integer)
        return generator.hlsl_integer_floating_binary_contract(None, "+", *pair)

    assert contract("uint64_t2")["integer_side"] == side
    assert contract("int2") is None
    with pytest.raises(DirectXContextualConversionError) as error:
        contract("uint64_t3")
    assert error.value.reason == "wide-integer-floating-lane-shape-mismatch"
