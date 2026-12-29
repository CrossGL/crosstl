"""Shader Model 6.8's ``Barrier`` outside work graphs, written as the barrier functions of Shader Model 5.

``Barrier(memory, semantics)`` names the memory it orders, or one resource, and whether the thread group synchronizes
(HLSL "Barrier", ``MEMORY_TYPE_FLAG`` and ``BARRIER_SEMANTIC_FLAG``). In a program without node shaders the memory is
that of resources and of ``groupshared`` variables, which the older functions order as well: ``Barrier(UAV_MEMORY,
DEVICE_SCOPE)`` is ``DeviceMemoryBarrier()``, and ``Barrier(ALL_MEMORY, DEVICE_SCOPE | GROUP_SYNC)`` is
``AllMemoryBarrierWithGroupSync()``. :func:`write_memory_barriers` renames the calls, so every target gets the
barrier it already has for the older function. A barrier limited to one resource or to the scope of the group becomes
one that orders more, which no program can tell from the values it reads.

Node shaders keep ``Barrier``, because the memory of their records has no older function. So does a call whose flags
are not constants.
"""

from .DirectxAst import BinaryOpNode, FunctionCallNode, FunctionNode
from .work_graph_import import NODE_STAGE

__all__ = ["write_memory_barriers"]

_BARRIER = "Barrier"
_DEVICE, _GROUP_SHARED = 1, 2
_MEMORY = {
    "UAV_MEMORY": _DEVICE,
    "GROUP_SHARED_MEMORY": _GROUP_SHARED,
    "NODE_INPUT_MEMORY": 4,
    "NODE_OUTPUT_MEMORY": 8,
    "ALL_MEMORY": 15,
}
_GROUP_SYNC = 1
_SEMANTICS = {"GROUP_SYNC": _GROUP_SYNC, "GROUP_SCOPE": 2, "DEVICE_SCOPE": 4}
_FUNCTIONS = {
    _DEVICE: "DeviceMemoryBarrier",
    _GROUP_SHARED: "GroupMemoryBarrier",
    _DEVICE | _GROUP_SHARED: "AllMemoryBarrier",
}


def _flags(expression, names):
    """The value of a combination of ``names`` and integers, or ``None`` for anything else."""
    if isinstance(expression, BinaryOpNode) and expression.op == "|":
        left = _flags(expression.left, names)
        right = _flags(expression.right, names)
        return None if left is None or right is None else left | right
    if isinstance(expression, bool):
        return None
    if isinstance(expression, int):
        return expression
    text = str(expression)
    if text in names:
        return names[text]
    digits = text.rstrip("uUlL")
    return int(digits) if digits.isdigit() else None


def _function_name(memory, semantics):
    synchronizes = bool(semantics & _GROUP_SYNC)
    ordered = memory & (_DEVICE | _GROUP_SHARED)
    if not ordered:
        return None
    return _FUNCTIONS[ordered] + ("WithGroupSync" if synchronizes else "")


def write_memory_barriers(ast, children) -> None:
    """Rename the ``Barrier`` calls of ``ast`` in place; ``children`` lists the children of a node."""
    functions = [f for f in ast.functions or [] if isinstance(f, FunctionNode)]
    if any(
        NODE_STAGE in (function.qualifiers or ()) or function.name == _BARRIER
        for function in functions
    ):
        return
    resources = {
        getattr(variable, "name", None) for variable in ast.global_variables or []
    }
    pending = [ast]
    while pending:
        node = pending.pop()
        if (
            isinstance(node, FunctionCallNode)
            and node.name == _BARRIER
            and len(node.args) == 2
        ):
            memory = _flags(node.args[0], _MEMORY)
            if memory is None and _root_name(node.args[0]) in resources:
                memory = _DEVICE
            semantics = _flags(node.args[1], _SEMANTICS)
            if memory is not None and semantics is not None:
                name = _function_name(memory, semantics)
                if name is not None:
                    node.name = name
                    node.args = []
                    continue
        pending.extend(
            child
            for child in children(node)
            if child is not None and not isinstance(child, (str, int, float, bool))
        )


def _root_name(expression):
    """The variable that ``expression`` names or takes an element of."""
    while hasattr(expression, "array"):
        expression = expression.array
    return str(getattr(expression, "name", expression))
