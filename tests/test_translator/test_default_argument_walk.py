"""Only a trailing default can let a call omit arguments."""

from types import SimpleNamespace

import pytest

from crosstl.translator import ast as A
from crosstl.translator.default_arguments import lower_default_arguments


def function(*parameters):
    return A.FunctionNode("scale", A.PrimitiveType("float"), list(parameters))


def test_no_call_walk_when_no_trailing_parameter_has_a_default():
    def walk():
        pytest.fail("no call in this program can take an omitted argument")

    templated = function({"default": 7})
    templated.template_parameters = ["T"]
    shader = SimpleNamespace(
        functions=[
            function(),
            function({"default": 3}, {}),
            function(A.ParameterNode("value", A.PrimitiveType("float"))),
            templated,
        ],
        walk=walk,
    )
    assert lower_default_arguments(shader) is shader


@pytest.mark.parametrize("value", [False, 0, 0.0])
def test_false_and_zero_in_a_stage_local_helper_are_defaults(value):
    call = A.FunctionCallNode(A.IdentifierNode("scale"), [])
    stage = SimpleNamespace(local_functions=[function({"default": value})])
    shader = SimpleNamespace(stages={"compute": stage}, walk=lambda: iter([call]))
    lower_default_arguments(shader)
    assert call.arguments == [value] and call.arguments[0] is value
    assert call.defaulted == 1


def test_a_later_translation_can_add_a_parameter_default():
    param = A.ParameterNode("x", A.PrimitiveType("float"))
    call = A.FunctionCallNode(A.IdentifierNode("scale"), [])
    shader = SimpleNamespace(statements=[function(param)], walk=lambda: iter([call]))
    lower_default_arguments(shader)
    assert call.arguments == []
    param.default_value = A.LiteralNode(1.5, A.PrimitiveType("float"))
    lower_default_arguments(shader)
    assert len(call.arguments) == 1
    assert call.arguments[0].value == 1.5
    assert call.arguments[0] is not param.default_value
