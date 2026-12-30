"""GLSL prototypes need isolated parameters but no copy of the helper's body."""

import pytest

from crosstl.translator.ast import (
    BlockNode,
    FunctionNode,
    IdentifierNode,
    ParameterNode,
    PrimitiveType,
    ReturnNode,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen


class _BodyRead(IdentifierNode):
    def __deepcopy__(self, memo):
        raise AssertionError("copied a statement while emitting the prototype")


@pytest.mark.parametrize("bind_parents", [True, False])
def test_only_the_signature_is_copied(monkeypatch, bind_parents):
    parameter = ParameterNode("value", PrimitiveType("float"))
    body = BlockNode([ReturnNode(_BodyRead("value"))])
    function = FunctionNode("sample", PrimitiveType("float"), [parameter], body)
    function.add_annotation("first_parameter", parameter)
    if bind_parents:
        function.bind_parent_links()
    generator = GLSLCodeGen()
    generator.glsl_function_target_names[id(function)] = "sample_renamed"

    def capture(prototype, *, stage_context):
        assert stage_context == "compute"
        assert prototype.name == "sample_renamed"
        assert prototype.body is None
        first = prototype.parameters[0]
        assert prototype.annotations["first_parameter"] is first
        assert first is not parameter and first.param_type is not parameter.param_type
        assert first.parent is (prototype if bind_parents else None)
        first.name = "local"
        first.qualifiers.append("in")
        return "declaration\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    result = generator.generate_glsl_function_declarations(
        [function, function], stage_context="compute"
    )
    assert result == "declaration\n"
    assert function.name == "sample" and function.body is body
    assert parameter.name == "value" and not parameter.qualifiers
    assert parameter.parent is (function if bind_parents else None)


def test_body_removal_keeps_an_aliased_parameter_list(monkeypatch):
    empty = []
    function = FunctionNode("empty", PrimitiveType("void"), empty, empty)
    generator = GLSLCodeGen()

    def capture(prototype, *, stage_context):
        assert prototype.body is None
        assert prototype.parameters == [] and prototype.parameters is not empty
        return "declaration\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    assert generator.generate_glsl_function_declarations([function]) == "declaration\n"
    assert function.parameters is function.body is empty
