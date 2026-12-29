"""Constant locals that a function takes through a pointer, for WGSL.

A pointer parameter that is not moved is an ``inout`` parameter after :mod:`.memory_pointers`, and WGSL output passes the
address of the argument to it. A WGSL ``let`` names a value and has no address (WGSL section 7), so
``const float k[2] = {3, 4}; read(k, i);`` declares a ``var`` that nothing writes.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions
from .rewrite import iter_subtree_nodes

__all__ = ["declare_addressed_locals"]

_REFERENCES = frozenset({"inout", "out"})


def declare_addressed_locals(program, target) -> None:
    """Declare the constant locals of ``program`` that a function takes the address of as variables."""
    if target != "wgsl" or not isinstance(program, A.ShaderNode):
        return
    references = {
        (function.name, position)
        for function in iter_functions(program)
        for position, parameter in enumerate(function.parameters or [])
        if isinstance(parameter.param_type, A.PointerType)
        or _REFERENCES & {str(q).lower() for q in parameter.qualifiers or []}
    }
    if not references:
        return
    for function in iter_functions(program):
        constants, addressed = {}, set()
        for node in iter_subtree_nodes(function.body):
            if isinstance(node, A.VariableNode) and not node.is_mutable:
                constants.setdefault(node.name, []).append(node)
            elif isinstance(node, A.FunctionCallNode):
                addressed.update(
                    argument.name
                    for position, argument in enumerate(node.arguments or [])
                    if isinstance(argument, A.IdentifierNode)
                    and (call_name(node), position) in references
                )
        for name in addressed & constants.keys():
            for declaration in constants[name]:
                declaration.is_mutable = True
