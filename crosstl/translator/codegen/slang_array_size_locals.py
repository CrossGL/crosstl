"""Slang output of the constant locals that size arrays.

A local ``const int N = 2;`` sizes an array in CrossGL, GLSL, HLSL and MSL. In Slang only a ``static const`` local
is a compile-time constant, so ``float a[N]`` after ``int N = 2;`` is an error ("expression does not evaluate to a
compile-time constant"). The locals an array size names, directly or through another constant local, are declared
``static const``. Every other constant local keeps its declaration.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.binding_constants import INTEGER_TYPES
from ..semantics.declared_types import _nodes
from ..semantics.hub_types import call_name
from ..semantics.storage_blocks import _declared_names, _walk, iter_functions
from .global_specialization_constants import split_global_specialization_constants
from .specialization_constants import (
    declares_specialization_id,
    specialization_dependent_constants,
)

__all__ = ["slang_array_size_locals"]


def _names(expression):
    """The names a constant ``expression`` reads, or ``None`` when it is not integer arithmetic on names."""
    if isinstance(expression, A.LiteralNode):
        return set()
    if isinstance(expression, A.IdentifierNode):
        return {expression.name}
    if isinstance(expression, A.UnaryOpNode) and expression.operator in {"-", "+", "~"}:
        return _names(expression.operand)
    if isinstance(expression, A.BinaryOpNode):
        left, right = _names(expression.left), _names(expression.right)
        return None if left is None or right is None else left | right
    if isinstance(expression, A.CastNode):
        integer = getattr(expression.target_type, "name", None) in INTEGER_TYPES
        return _names(expression.expression) if integer else None
    if isinstance(expression, A.FunctionCallNode):
        arguments = list(expression.arguments or [])
        if call_name(expression) in INTEGER_TYPES and len(arguments) == 1:
            return _names(arguments[0])
    return None


def slang_array_size_locals(program) -> frozenset[str]:
    """The names of the constant locals of ``program`` that its array sizes need as ``static const``."""
    sized = set()
    for node in _nodes(program):
        if isinstance(node, A.ArrayType):
            size = node.size
            sized |= {size} if isinstance(size, str) else _names(size) or set()
    if not sized:
        return frozenset()
    parameters, declarations = set(), {}
    for function in iter_functions(program):
        parameters.update(getattr(p, "name", None) for p in function.parameters or [])
        for node in _walk(function.body):
            if isinstance(node, A.VariableNode):
                declarations.setdefault(node.name, []).append(node)
    module_constants, _ = split_global_specialization_constants(program)
    dependent = specialization_dependent_constants(
        module_constants, declares_specialization_id
    )
    constants = {
        constant.name for constant in module_constants if constant.name not in dependent
    }
    # Metal's ``constant`` globals, which are written as ``static const``.
    constants |= {
        variable.name
        for variable in getattr(program, "global_variables", None) or []
        if "constant" in (getattr(variable, "qualifiers", None) or [])
        and not getattr(variable, "attributes", None)
        and _names(getattr(variable, "initial_value", None)) is not None
    }
    constants -= _declared_names(program)
    reads = {}
    for name, nodes in declarations.items():
        values = [
            None if node.is_mutable else _names(getattr(node, "initial_value", None))
            for node in nodes
        ]
        if name not in parameters and None not in values:
            reads[name] = set().union(*values)
    # A constant that reads a run-time value is a run-time value itself.
    while True:
        run_time = [n for n, names in reads.items() if names - constants - reads.keys()]
        if not run_time:
            break
        for name in run_time:
            del reads[name]
    needed, pending = set(), [name for name in sized if name in reads]
    while pending:
        name = pending.pop()
        if name not in needed:
            needed.add(name)
            pending.extend(reads[name] & reads.keys())
    return frozenset(needed)
