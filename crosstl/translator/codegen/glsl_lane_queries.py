"""Lane index and width queries under OpenGL software subgroup lowering.

Neither query exchanges data. Even under divergent control flow the lane is
the workgroup index modulo the configured width and the width is independent
of the number of active invocations. Use the same aliases as entry inputs.
"""

from ..ast import FunctionCallNode, IdentifierNode, WaveOpNode

LANE_QUERIES = {
    "WaveGetLaneIndex": "gl_SubgroupInvocationID",
    "WaveGetLaneCount": "gl_SubgroupSize",
}


def import_software_lane_queries(program, intermediate):
    """Read GLSL's reserved input names as lane queries before linking other sources."""
    from ..semantics.rewrite import replace_identifier

    program.annotations["glsl_software_subgroups"] = True
    for operation, name in LANE_QUERIES.items():
        if name in intermediate:
            replace_identifier(program, name, WaveOpNode(operation, []))


def is_lane_query(codegen, node):
    """Whether ``node`` is a lane query: a wave op or its call spelling."""
    if isinstance(node, WaveOpNode):
        return node.operation in LANE_QUERIES
    if isinstance(node, FunctionCallNode):
        name = codegen.function_call_name(node)
        return codegen.glsl_wave_operation_name(name) in LANE_QUERIES
    return False


def reads_system_input(codegen, node, inputs):
    """Whether ``node`` names a subgroup system input or queries the lane or width."""
    if isinstance(node, IdentifierNode) and node.name in inputs:
        return True
    return is_lane_query(codegen, node)


def lane_query_expression(codegen, operation, arguments):
    """The software expression for a zero-argument lane query, or ``None``."""
    if codegen.software_subgroup_width is None or arguments:
        return None
    semantic = LANE_QUERIES.get(operation)
    if semantic is None:
        return None
    return codegen.stage_input_builtin_alias(semantic, "compute")
