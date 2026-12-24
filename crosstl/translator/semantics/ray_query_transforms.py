"""Object and world transform matrices of ray queries, spelled as the target has them.

CrossGL accepts three spellings of the same matrix. ``q.CommittedObjectToWorld()``, from GLSL and Rust, and
``q.CommittedObjectToWorld3x4()``, from HLSL, are both the ``mat4x3`` that transforms a ``vec4`` column.
``q.CommittedObjectToWorld4x3()`` is its transpose. HLSL has only the two spellings with a size; GLSL and SPIR-V have
only the one matrix, so the transpose is taken there.
"""

from __future__ import annotations

from .. import ast as A
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["lower_ray_query_transforms"]

_TRANSFORMS = frozenset(
    f"{hit}{matrix}"
    for hit in ("Candidate", "Committed")
    for matrix in ("ObjectToWorld", "WorldToObject")
)
_HLSL_TARGETS = frozenset({"directx", "hlsl", "dxil"})
_ONE_MATRIX_TARGETS = frozenset({"opengl", "glsl", "vulkan", "spirv"})


def _query_call(node):
    """``(operation, query)`` of a ray query call without arguments, or ``None``."""
    if isinstance(node, A.RayQueryOpNode):
        return None if node.arguments else (node.operation, node.query_expr)
    if isinstance(node, A.FunctionCallNode) and not node.arguments:
        callee = node.function
        if isinstance(callee, A.MemberAccessNode):
            return callee.member, getattr(callee, "object_expr", callee.object)
    return None


def _call(query, operation):
    return A.FunctionCallNode(A.MemberAccessNode(query, operation), [])


def _lowered(node, hlsl):
    call = _query_call(node)
    if call is None:
        return None
    operation, query = call
    if hlsl:
        return _call(query, f"{operation}3x4") if operation in _TRANSFORMS else None
    matrix = str(operation).removesuffix("4x3")
    if matrix == operation or matrix not in _TRANSFORMS:
        return None
    return A.FunctionCallNode(A.IdentifierNode("transpose"), [_call(query, matrix)])


def lower_ray_query_transforms(program, target) -> int:
    """Respell the transform matrices of ray queries for ``target``; returns how many calls changed."""
    target = str(target or "").lower()
    hlsl = target in _HLSL_TARGETS
    if not (hlsl or target in _ONE_MATRIX_TARGETS) or not isinstance(
        program, A.ShaderNode
    ):
        return 0
    changed = 0
    pending = [program]
    while pending:
        node = pending.pop()
        for slot in child_slot_list(node):
            child = get_child(node, *slot)
            replacement = _lowered(child, hlsl)
            if replacement is not None:
                set_child(node, *slot, replacement)
                child = replacement
                changed += 1
            pending.append(child)
    return changed
