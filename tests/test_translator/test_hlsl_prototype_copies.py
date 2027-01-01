"""HLSL prototypes keep the signature and its resource analysis isolated."""

import pytest

from crosstl.translator import parse
from crosstl.translator.ast import (
    BlockNode,
    FunctionNode,
    IdentifierNode,
    ParameterNode,
    PrimitiveType,
    ReturnNode,
)
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen


class _BodyRead(IdentifierNode):
    def __deepcopy__(self, memo):
        raise AssertionError("copied a statement when emitting an HLSL declaration")


@pytest.mark.parametrize("bind_parents", [True, False])
def test_prototypes_copy_the_signature_without_visiting_statements(
    monkeypatch, bind_parents
):
    parameter = ParameterNode("value", PrimitiveType("float"))
    body = BlockNode([ReturnNode(_BodyRead("value"))])
    function = FunctionNode("get_value", PrimitiveType("float"), [parameter], body)
    function.add_annotation("first_parameter", parameter)
    if bind_parents:
        function.bind_parent_links()
    generator = HLSLCodeGen()

    def capture(prototype):
        assert prototype.body is None
        first = prototype.parameters[0]
        assert first is not parameter and first.param_type is not parameter.param_type
        assert prototype.annotations["first_parameter"] is first
        assert first.parent is (prototype if bind_parents else None)
        first.name = "changed"
        first.qualifiers.append("in")
        return "float get_value(float value);\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    result = generator.generate_hlsl_function_declarations([function, function])
    assert result == "float get_value(float value);\n"
    assert parameter.name == "value" and not parameter.qualifiers
    assert parameter.parent is (function if bind_parents else None)
    assert function.body is body


def test_image_and_view_analysis_reaches_the_copied_parameter(monkeypatch):
    program = parse("""
        shader Images {
            image2D target;
            void store(image2D dest) { imageStore(dest, ivec2(0), vec4(1.0)); }
            void run() { store(target); }
        }
        """)
    function = program.functions[0]
    parameter = function.parameters[0]
    generator = HLSLCodeGen()
    texels = generator.storage_parameter_texels
    texels.prepare(program)
    view = object()
    views = generator.hlsl_view_storage_array_parameters
    views[id(parameter)] = (parameter, view)

    def capture(prototype):
        copied = prototype.parameters[0]
        assert copied is not parameter
        assert texels.joined_globals(copied) == [program.global_variables[0]]
        assert views[id(copied)] == (copied, view)
        return "prototype\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    assert generator.generate_hlsl_function_declarations([function]) == "prototype\n"


def test_a_body_shared_with_the_parameter_list_is_only_removed_from_the_body(
    monkeypatch,
):
    empty = []
    function = FunctionNode("empty", PrimitiveType("void"), empty, empty)
    generator = HLSLCodeGen()

    def capture(prototype):
        assert prototype.body is None
        assert prototype.parameters == [] and prototype.parameters is not empty
        return "void empty();\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    assert (
        generator.generate_hlsl_function_declarations([function]) == "void empty();\n"
    )
    assert function.parameters is function.body is empty


def test_custom_function_copy_and_omitted_declarations(monkeypatch):
    class Extension(FunctionNode):
        __slots__ = ("tag",)

        def __deepcopy__(self, memo):
            result = Extension(self.name, self.return_type, [], self.body)
            result.tag = "extension"
            return result

    generator = HLSLCodeGen()
    return_type = PrimitiveType("void")
    extension = Extension("special", return_type, [], BlockNode([]))
    declaration = FunctionNode("no_body", return_type, [])
    blocked = FunctionNode("unsupported", return_type, [], BlockNode([]))
    generator.unsupported_glsl_buffer_block_functions["unsupported"] = True

    def capture(prototype):
        assert prototype.tag == "extension"
        assert prototype.body is None
        return "void special();\n"

    monkeypatch.setattr(generator, "generate_function", capture)
    functions = [declaration, extension, blocked]
    assert (
        generator.generate_hlsl_function_declarations(functions) == "void special();\n"
    )
