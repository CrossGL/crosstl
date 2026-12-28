"""Indexing buffer-taking calls must preserve overload and stage resolution."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics import buffer_array_arguments as args

FLOAT = A.PrimitiveType("float")
PTR = A.PointerType(FLOAT)
BUFFER = A.PrimitiveType("RWStructuredBuffer")


def helper(name, *parameters):
    params = [A.ParameterNode(f"p{i}", t) for i, t in enumerate(parameters)]
    return A.FunctionNode(name, FLOAT, params, A.BlockNode([]))


def program(*functions):
    return A.ShaderNode(
        "probe", A.ExecutionModel.COMPUTE_KERNEL, functions=list(functions)
    )


def test_only_unique_definitions_contribute_buffer_positions():
    pointer = helper("take", PTR)
    scalar = helper("take", FLOAT)
    two = helper("take", FLOAT, BUFFER)
    generic = helper("take", FLOAT, PTR)
    generic.generic_params = ["T"]
    prototype = helper("take", PTR, FLOAT)
    prototype.body = None
    assert args._pointer_parameters(
        program(pointer, scalar, two, generic, prototype)
    ) == {("take", 2): (two, [1])}
    assert not args._pointer_parameters(program(scalar, pointer, pointer))


def test_stage_functions_and_new_copies_are_visible_between_rounds():
    main = helper("main", PTR)
    local = helper("take", PTR, FLOAT, BUFFER)
    stage = A.StageNode(A.ShaderStage.COMPUTE, main, local_functions=[local])
    shader = program()
    shader.stages = {stage.stage: stage}
    targets = args._pointer_parameters(shader)
    assert targets == {("take", 3): (local, [0, 2]), ("main", 1): (main, [0])}
    copy = helper("take_copy", BUFFER, FLOAT)
    stage.local_functions.append(copy)
    assert args._pointer_parameters(shader) == {
        **targets,
        ("take_copy", 2): (copy, [0]),
    }
    shader.functions.append(helper("take", FLOAT, FLOAT, FLOAT))
    assert ("take", 3) not in args._pointer_parameters(shader)


def unexpected(*args):
    pytest.fail("a program without copies should not need this walk")


def test_scalar_only_program_skips_the_scoped_walk(monkeypatch):
    monkeypatch.setattr(args._PassedBuffers, "run_program", unexpected)
    args.pass_buffer_array_indices(program(helper("f", FLOAT)), "opengl")


def test_no_buffer_array_argument_skips_the_name_and_cleanup_walks(monkeypatch):
    shader = program(helper("take", PTR), helper("main"))
    call = A.FunctionCallNode(A.IdentifierNode("take"), [A.IdentifierNode("single")])
    shader.functions[1].body.statements.append(A.ExpressionStatementNode(call))
    monkeypatch.setattr(args, "declared_names", unexpected)
    monkeypatch.setattr(args, "read_names", unexpected)
    monkeypatch.setattr(A.BlockNode, "walk", unexpected)
    args.pass_buffer_array_indices(shader, "opengl")
    assert call.function.name == "take"


def test_reserve_existing_names_only_once_and_keep_new_names_unique(monkeypatch):
    copies = args._Copies(program())
    monkeypatch.setattr(args, "declared_names", lambda _: {"helper"})
    monkeypatch.setattr(args, "read_names", lambda _: {"helper_2"})
    assert copies.unique("helper") == "helper_3"
    monkeypatch.setattr(args, "declared_names", unexpected)
    monkeypatch.setattr(args, "read_names", unexpected)
    assert copies.unique("helper") == "helper_4"
