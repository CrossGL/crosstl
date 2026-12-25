"""Hit objects of SPV_EXT_shader_invocation_reorder and SPV_NV_shader_invocation_reorder, as CrossGL's ``dx::HitObject``.

An instruction takes a pointer to its hit object, as the GLSL functions take the variable; CrossGL's form of each is
described in :mod:`crosstl.backend.GLSL.hit_objects`. The payload and attribute operands become the location of the
variable, as in :mod:`.ray_tracing_import`. An instruction with no counterpart there (motion blur, shader record handles,
hits recorded from a ray query or from separate operands) is refused.
"""

from __future__ import annotations

from ..GLSL.hit_objects import HIT_OBJECT, HIT_OBJECT_QUERIES, REORDER_THREAD
from .ray_tracing_import import SpirvInstructionUnsupportedError, ray_statement
from .VulkanAst import AssignmentNode, FunctionCallNode, MethodCallNode

__all__ = ["HIT_OBJECT_TYPES", "hit_object_query", "ray_statements"]

HIT_OBJECT_TYPES = frozenset({"OpTypeHitObjectEXT", "OpTypeHitObjectNV"})
_PREFIX = "OpHitObject"
_REORDER = "OpReorderThread"
# Instruction -> what it does in turn. The first group starts with the operands of a trace.
_TRACES = {
    "OpHitObjectTraceRay": ("TraceRay",),
    "OpHitObjectTraceReorderExecute": ("TraceRay", "reorder", "Invoke"),
}
_EXECUTIONS = {
    "OpHitObjectExecuteShader": ("Invoke",),
    "OpHitObjectReorderExecuteShader": ("reorder", "Invoke"),
}
# Operands of a trace between the hit object and the payload.
_TRACE_OPERANDS = 10


def _operation(opcode):
    """``opcode`` without its prefix and the suffix of its extension, or ``None`` when no hit object is involved."""
    if not opcode.startswith((_PREFIX, _REORDER)):
        return None
    return opcode[: -len("EXT")] if opcode.endswith("EXT") else opcode[: -len("NV")]


def hit_object_query(opcode, operands, expression, result_type):
    """The read of a hit object that has a result, or ``None`` for another instruction."""
    operation = _operation(opcode)
    if operation is None:
        return None
    query = HIT_OBJECT_QUERIES.get(f"hitObject{operation[len(_PREFIX) :]}EXT")
    if query is None or len(operands) != 2:
        raise SpirvInstructionUnsupportedError(opcode)
    method, converted = query
    read = MethodCallNode(expression(operands[1]), method, [])
    name = (result_type or {}).get("name")
    if name in ("int", "uint"):
        # CrossGL's methods give unsigned integers; the result of the instruction may have either sign.
        converted = "int" if name == "int" else None
    return FunctionCallNode(converted, [read]) if converted else read


def _hit_object_statements(opcode, operands, expression, locations):
    """The CrossGL statements of a hit object instruction without a result, or ``None`` for another instruction."""
    operation = _operation(opcode)
    if operation is None:
        return None

    def location(operand):
        if operand not in locations:
            raise SpirvInstructionUnsupportedError(
                opcode,
                f"names {operand}, which is not a ray payload or attribute variable",
            )
        return locations[operand]

    def call(function, arguments):
        return FunctionCallNode(f"{HIT_OBJECT}::{function}", arguments)

    def reorder(arguments):
        return FunctionCallNode(REORDER_THREAD, arguments)

    if operation == "OpReorderThreadWithHint":
        return [reorder([expression(operand) for operand in operands])]
    target, *rest = operands
    count = len(rest)
    if operation == "OpReorderThreadWithHitObject":
        return [reorder([expression(operand) for operand in operands])]
    if operation == "OpHitObjectRecordEmpty":
        return [AssignmentNode(expression(target), call("MakeNop", []))]
    if operation == "OpHitObjectRecordMiss" and count in (5, 6):
        # NVIDIA's instruction has no ray flags.
        flags = ["0"] if count == 5 else []
        ray = [*flags, *(expression(operand) for operand in rest)]
        return [AssignmentNode(expression(target), call("MakeMiss", ray))]
    if operation == "OpHitObjectSetShaderBindingTableRecordIndex" and count == 1:
        index = expression(rest[0])
        return [MethodCallNode(expression(target), "SetShaderTableIndex", [index])]
    if operation == "OpHitObjectGetAttributes" and count == 1:
        return [
            MethodCallNode(expression(target), "GetAttributes", [location(rest[0])])
        ]
    traced = _TRACE_OPERANDS if operation in _TRACES else 0
    steps = _TRACES.get(operation) or _EXECUTIONS.get(operation)
    if steps is None or count < traced + 1:
        raise SpirvInstructionUnsupportedError(opcode)
    payload = location(rest[traced])
    hint = [expression(operand) for operand in rest[traced + 1 :]]
    statements = []
    for step in steps:
        if step == "TraceRay":
            ray = [expression(operand) for operand in rest[:traced]]
            statements.append(
                AssignmentNode(expression(target), call(step, [*ray, payload]))
            )
        elif step == "reorder":
            statements.append(reorder([expression(target), *hint]))
        else:
            statements.append(call(step, [expression(target), payload]))
    return statements


def ray_statements(opcode, operands, expression, locations):
    """The CrossGL statements of a ray tracing, mesh or hit object instruction without a result; empty for others."""
    statements = _hit_object_statements(opcode, operands, expression, locations)
    if statements is not None:
        return statements
    call = ray_statement(opcode, operands, expression, locations)
    return [] if call is None else [call]
