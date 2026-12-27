"""Ray query instructions of SPIR-V as the methods of CrossGL's ``RayQuery``.

``OpRayQueryGetIntersectionTKHR`` and the other reads of a hit take a constant that chooses the candidate hit, 0, or the
committed one, 1 (SPV_KHR_ray_query). CrossGL has a method for each, as DXR does. Its methods give unsigned integers,
where SPIR-V's result may be signed.
"""

from __future__ import annotations

from ...translator.ray_query_vocabulary import (
    GLSL_HIT_METHODS,
    GLSL_QUERY_METHODS,
    ray_query_result_type,
)
from .ray_tracing_import import SpirvInstructionUnsupportedError
from .VulkanAst import FunctionCallNode, MethodCallNode, UnaryOpNode

__all__ = ["ray_query_call"]

_COMMITTED = {"0": False, "0u": False, "1": True, "1u": True}


def ray_query_call(opcode, function, operands, result_type=None):
    """The call for the instruction ``opcode``, which GLSL spells ``function``, with its operands as expressions."""
    query, *arguments = operands
    if function == "rayQueryGetIntersectionCandidateAABBOpaqueEXT":
        # CrossGL follows DXR, which asks whether the candidate is non-opaque.
        method = "CandidateProceduralPrimitiveNonOpaque"
        return UnaryOpNode("!", MethodCallNode(query, method, []))
    method = GLSL_QUERY_METHODS.get(function)
    if method is None and function in GLSL_HIT_METHODS and arguments:
        hit = arguments.pop(0)
        committed = _COMMITTED.get(str(getattr(hit, "value", hit)))
        if committed is not None:
            method = GLSL_HIT_METHODS[function][committed]
    if method is None:
        raise SpirvInstructionUnsupportedError(opcode)
    read = MethodCallNode(query, method, arguments)
    if (result_type or {}).get("name") == "int" and ray_query_result_type(
        method
    ) == "uint":
        return FunctionCallNode("int", [read])
    return read
