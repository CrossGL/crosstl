"""Splitting declarations supplied by a header without copying unrelated kernels."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics import pointer_members


def _program(body):
    return parse(
        "shader K { struct Header { ptr<uint> data; uint count; }; " + body + " }"
    )


def _members(program):
    return {
        struct.name: [member.name for member in struct.members]
        for struct in program.structs
    }


def test_an_unused_header_splits_only_its_declarations(monkeypatch):
    program = _program(
        "struct Empty { ptr<float> value; };"
        "struct Outer { Header inner; Empty removed; uint flag; };"
        "void read(uint word) { float x = *(float*)&word; }"
    )

    def unexpected(*_args):
        pytest.fail("An unused structure needs no new local names")

    monkeypatch.setattr(pointer_members, "_taken", unexpected)
    pointer_members.split_pointer_members(program, "vulkan", "cuda")
    assert _members(program) == {"Header": ["count"], "Outer": ["inner", "flag"]}
    assert program.annotations[pointer_members.WORD_VIEWS] is True


def test_a_live_header_parameter_still_splits():
    program = _program("uint read(Header item) { return item.data[0] + item.count; }")
    pointer_members.split_pointer_members(program, "wgsl", "cuda")
    assert _members(program) == {"Header": ["count"]}
    assert [parameter.name for parameter in program.functions[0].parameters] == [
        "item",
        "item_data",
    ]


@pytest.mark.parametrize(
    "expression",
    [
        A.LambdaNode([], A.BlockNode([])),
        A.IdentifierNode("Header"),
        A.FunctionCallNode(A.IdentifierNode("Header"), []),
        A.ConstructorNode(A.NamedType("Header"), []),
        A.CastNode(A.IdentifierNode("value"), A.NamedType("Header")),
        A.PointerReinterpretNode(
            A.IdentifierNode("value"), A.PointerType(A.NamedType("Header"))
        ),
    ],
)
def test_unsupported_uses_without_a_local_still_keep_every_member(expression):
    program = _program("void read() { }")
    program.functions[0].body.statements.append(A.ExpressionStatementNode(expression))
    pointer_members.split_pointer_members(program, "wgsl", "cuda")
    assert _members(program) == {"Header": ["data", "count"]}


def test_a_stage_local_function_can_keep_the_header_in_use():
    program = _program("void read() {} void local() { Header* p; }")
    entry, helper = program.functions
    program.functions = []
    program.stages = {
        A.ShaderStage.COMPUTE: A.StageNode(
            A.ShaderStage.COMPUTE, entry, local_functions=[helper]
        )
    }
    pointer_members.split_pointer_members(program, "wgsl", "cuda")
    assert _members(program) == {"Header": ["data", "count"]}


def test_a_global_header_keeps_its_pointer():
    program = _program("Header args; void read() { }")
    pointer_members.split_pointer_members(program, "wgsl", "cuda")
    assert _members(program) == {"Header": ["data", "count"]}


def test_only_a_private_nonstatic_pointer_in_a_spirv_kernel_library_requires_splitting():
    program = _program("void load() { Header item; } void other() {}")
    header = program.structs[0]
    member = header.members[0]
    member.member_type = A.PointerType(A.PrimitiveType("uint"), address_space="device")
    load, other = program.functions
    program.functions = []
    compute = A.ShaderStage.COMPUTE
    program.stages = A.StageMap()
    program.stages.append(compute, A.StageNode(compute, load))
    refused = pointer_members.refused_pointer_members

    assert not refused(program, "vulkan")
    program.stages.append(compute, A.StageNode(compute, other))
    assert refused(program, "vulkan")
    assert not refused(program, "opengl")

    program.stages.stage_at(compute, 0).stage = A.ShaderStage.FRAGMENT
    assert not refused(program, "vulkan")
    program.stages.stage_at(compute, 0).stage = compute
    member.attributes = [A.AttributeNode("static")]
    assert not refused(program, "vulkan")
    member.attributes = []
    load.parameters.append(A.ParameterNode("args", A.NamedType("Header")))
    assert not refused(program, "vulkan")
    load.parameters.clear()
    program.global_variables.append(
        A.VariableNode("shared_header", A.NamedType("Header"))
    )
    assert not refused(program, "vulkan")
