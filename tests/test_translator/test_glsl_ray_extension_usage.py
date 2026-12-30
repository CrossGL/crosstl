"""A ray extension may be needed by one stage or one helper only."""

import pytest

from crosstl.translator.ast import (
    ArrayAccessNode,
    BlockNode,
    ExecutionModel,
    FunctionCallNode,
    FunctionNode,
    IdentifierNode,
    MemberAccessNode,
    NamedType,
    PrimitiveType,
    RayQueryOpNode,
    ShaderNode,
    ShaderStage,
    StageNode,
    VariableNode,
)
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen

_QUERY = "#extension GL_EXT_ray_query : require"
_POSITION = "#extension GL_EXT_ray_tracing_position_fetch : require"
_METHOD = "CandidateTriangleVertexPositions"


def _helper(name, *statements):
    return FunctionNode(name, PrimitiveType("void"), [], BlockNode(list(statements)))


def _shader(*helpers):
    return ShaderNode("test", ExecutionModel.GENERAL_PURPOSE, functions=list(helpers))


def _query():
    return VariableNode("q", NamedType("rayQueryEXT"))


def _positions():
    receiver = ArrayAccessNode(IdentifierNode("q"), IdentifierNode("idx"))
    return FunctionCallNode(MemberAccessNode(receiver, _METHOD), [])


@pytest.mark.parametrize(
    "phase", ["default_glsl_version_line", "glsl_stage_extension_lines"]
)
def test_non_ray_node_inspected_once_per_phase(monkeypatch, phase):
    generator = GLSLCodeGen()
    marker = IdentifierNode("value")
    shader = _shader(_helper("work", marker))
    original = generator.ray_extension_type_nodes
    inspected = 0

    def inspect(node):
        nonlocal inspected
        if node is marker:
            inspected += 1
        return original(node)

    monkeypatch.setattr(generator, "ray_extension_type_nodes", inspect)
    getattr(generator, phase)(shader)
    assert inspected == 1


@pytest.mark.parametrize("kind", ["method", "operation"])
def test_receiver_after_use_and_across_roots(kind):
    generator = GLSLCodeGen()
    fetch = (
        _positions()
        if kind == "method"
        else RayQueryOpNode(_METHOD, IdentifierNode("q"), [])
    )
    current = _shader(_helper("read", fetch, _query()))
    assert _POSITION in generator.glsl_stage_extension_lines(current, "compute")

    other = _shader(_helper("read", fetch), _helper("other", _query()))
    lines = generator.glsl_stage_extension_lines(other, "compute")
    assert _QUERY in lines and _POSITION not in lines
    other.global_variables.append(_query())
    assert _POSITION in generator.glsl_stage_extension_lines(other, "compute")
    other.global_variables.clear()
    assert _POSITION not in generator.glsl_stage_extension_lines(other, "compute")


def test_only_the_selected_stages_contribute_positions():
    generator = GLSLCodeGen()
    shader = _shader()
    compute = ShaderStage.COMPUTE
    hit = ShaderStage.RAY_CLOSEST_HIT
    shader.stages.append(compute, StageNode(compute, _helper("kernel")))
    shader.stages.append(
        hit,
        StageNode(
            hit, _helper("hit", IdentifierNode("gl_HitTriangleVertexPositionsEXT"))
        ),
    )
    assert _POSITION in generator.glsl_stage_extension_lines(shader, hit)
    assert _POSITION not in generator.glsl_stage_extension_lines(shader, compute)
    assert _POSITION in generator.glsl_stage_extension_lines(shader)


def test_direct_position_builtin_needs_no_named_receiver():
    call = FunctionCallNode(
        IdentifierNode("rayQueryGetIntersectionTriangleVertexPositionsEXT"), []
    )
    shader = _shader(_helper("read", call))
    assert _POSITION in GLSLCodeGen().glsl_stage_extension_lines(shader)


def test_ray_stages_do_not_also_need_ray_query_for_an_acceleration_structure():
    generator = GLSLCodeGen()
    shader = _shader()
    shader.global_variables.append(
        VariableNode("scene", NamedType("accelerationStructureEXT"))
    )
    assert _QUERY in generator.glsl_stage_extension_lines(shader)
    stage = ShaderStage.RAY_MISS
    shader.stages.append(stage, StageNode(stage, _helper("miss")))
    assert _QUERY not in generator.glsl_stage_extension_lines(shader)
    shader.global_variables.append(_query())
    assert _QUERY in generator.glsl_stage_extension_lines(shader)
