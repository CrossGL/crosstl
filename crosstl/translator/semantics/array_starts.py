"""Arrays that a call passes by the address of their first element.

A Metal function with the parameter ``thread int pos[4]`` takes a pointer, so ``fill(&pos[0])`` and ``fill(pos)`` are
one call ([dcl.fct]/5, [conv.array]). The targets without pointers pass the array itself, which only the second form
names. :func:`pass_whole_arrays` writes the first form as the second where the array and the parameter have one size.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes
from .hub_types import call_name, iter_functions
from .memory_places import literal_int

__all__ = ["pass_whole_arrays"]

# These declare such parameters as pointers; the HLSL generator passes the array and the place in it.
_POINTER_TARGETS = frozenset(
    {"cgl", "crossgl", "cuda", "directx", "hip", "hlsl", "metal", "opencl"}
)


def _extent(value_type):
    """What tells the size of the array type ``value_type``: a number or the name of a constant."""
    if not isinstance(value_type, A.ArrayType):
        return None
    size = value_type.size
    return size.name if isinstance(size, A.IdentifierNode) else literal_int(size)


def _started_array(argument):
    """The name of the variable ``a`` in ``&a[0]``, or ``None``."""
    if isinstance(argument, A.UnaryOpNode) and argument.operator == "&":
        element = argument.operand
        if (
            isinstance(element, A.ArrayAccessNode)
            and isinstance(element.array_expr, A.IdentifierNode)
            and literal_int(element.index_expr) == 0
        ):
            return element.array_expr.name
    return None


def _extents(function, nodes):
    """Name -> the extents that ``function`` declares variables of this name with."""
    found = {}
    for parameter in function.parameters or []:
        found.setdefault(parameter.name, set()).add(_extent(parameter.param_type))
    for node in nodes:
        if isinstance(node, A.VariableNode):
            found.setdefault(node.name, set()).add(_extent(node.var_type))
    return found


def pass_whole_arrays(program, target) -> None:
    """Pass the array ``a`` instead of ``&a[0]`` to the functions of ``program`` that take an array of its size."""
    if str(target or "").lower() in _POINTER_TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    functions = {}
    for function in iter_functions(program):
        functions.setdefault(function.name, []).append(function)
    for function in iter_functions(program):
        nodes = list(function_body_nodes(function)) if function.body else []
        extents = None
        for node in nodes:
            if not isinstance(node, A.FunctionCallNode):
                continue
            for position, argument in enumerate(node.arguments or []):
                name = _started_array(argument)
                if name is None:
                    continue
                extents = extents or _extents(function, nodes)
                taken = {
                    _extent(callee.parameters[position].param_type)
                    for callee in functions.get(call_name(node), ())
                    if len(callee.parameters or []) == len(node.arguments)
                }
                if None not in taken and len(taken) == 1 and taken == extents.get(name):
                    node.arguments[position] = argument.operand.array_expr
