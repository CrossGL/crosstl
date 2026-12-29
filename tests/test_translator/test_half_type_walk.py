"""Binary16 declaration checks include late-bound types, buffer bit casts and nested matrices."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics.half import (
    HalfFloatUnsupportedError,
    HalfLegalizer,
    legalize_half_floats,
)


def _program():
    return A.ShaderNode("probe", A.ExecutionModel.COMPUTE_KERNEL)


@pytest.mark.parametrize("cast_first", [False, True])
@pytest.mark.parametrize("parameter", [False, True])
def test_only_a_bit_read_and_a_half_buffer_together_require_legalization(
    cast_first, parameter
):
    program = _program()
    buffer = A.NamedType("StructuredBuffer", [A.PrimitiveType("half")])
    declaration = (
        A.ParameterNode("data", buffer) if parameter else A.VariableNode("data", buffer)
    )
    read = A.ArrayAccessNode(
        A.IdentifierNode("data"), A.LiteralNode(0, A.PrimitiveType("int"))
    )
    cast = A.FunctionCallNode(A.IdentifierNode("asuint16"), [read])
    first, second = (cast, declaration) if cast_first else (declaration, cast)
    program.parts = [first]
    legalizer = HalfLegalizer(program, "cgl", "vulkan")
    assert not legalizer._mentions_half()
    program.parts.append(second)
    assert legalizer._mentions_half()
    buffer.generic_args[0] = A.PrimitiveType("float")
    assert not legalizer._mentions_half()


@pytest.mark.parametrize(
    "field", ["var_type", "param_type", "return_type", "member_type", "const_type"]
)
def test_declaration_fields_added_later_are_retyped_and_verified(field):
    program = _program()
    declaration = A.ASTNode()
    program.extra = declaration
    legalizer = HalfLegalizer(program, "cgl", "vulkan")
    assert not legalizer._mentions_half()
    original = A.PrimitiveType("half")
    setattr(declaration, field, original)
    declaration.vtype = original
    assert legalizer._mentions_half()
    with pytest.raises(HalfFloatUnsupportedError) as error:
        legalizer.verify()
    assert error.value.reason_code == "unlegalized"
    legalizer.retype()
    actual = getattr(declaration, field)
    assert actual.name == "float"
    assert declaration.vtype is (
        actual if field in ("var_type", "param_type") else original
    )
    legalizer.verify()


def test_nested_unshaped_matrix_is_refused_before_reserved_helper_names():
    program = _program()
    program.functions.append(
        A.FunctionNode("cgl_half_round", A.PrimitiveType("void"), [])
    )
    matrix = A.NamedType("half3x3")
    element = A.NamedType("Wrapper", [matrix])
    buffer = A.NamedType("StructuredBuffer", [element])
    program.global_variables.append(A.VariableNode("data", buffer))
    with pytest.raises(HalfFloatUnsupportedError) as error:
        legalize_half_floats(program, "cgl", "vulkan")
    assert error.value.reason_code == "matrix"
