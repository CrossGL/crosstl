"""Arguments of overloaded functions, converted to the parameter type of the overload that the source calls.

HLSL has types of its own for ``-1`` and ``1.0``, which convert to every number type equally well, and it ranks the
conversion of a ``bool`` to ``int`` no higher than the one to ``float``. DXC therefore finds ``f(-1)`` ambiguous beside
``uint f(int x)`` and ``uint f(uint x)``, where C++ and MSL call the first. :func:`convert_overload_arguments` writes
``f(int(-1))``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import HubType, call_name
from .lane_reads import type_spelling
from .overloaded_functions import (
    _argument_type,
    _overloads,
    _signature,
    fitting_overloads,
)
from .rewrite import call
from .scoped_walk import ScopedWalker, program_stages

__all__ = ["convert_overload_arguments"]

TARGETS = frozenset({"directx", "slang"})
_WRITTEN = frozenset({"out", "inout"})


def convert_overload_arguments(program, target) -> None:
    """Convert the arguments of calls whose overload ``target`` would not find by the types that they have there."""
    if target not in TARGETS or not isinstance(program, A.ShaderNode):
        return
    groups = {}
    for owner in [
        program.functions,
        *(s.local_functions for s in program_stages(program)),
    ]:
        for name, group in _overloads(owner).items():
            groups.setdefault(name, []).extend(group)
    if groups:
        _Arguments(program, groups).run_program()


class _Arguments(ScopedWalker):
    infers_locals = True

    def __init__(self, program, groups):
        super().__init__(program)
        self.groups = groups

    def visit(self, node):
        if (
            not isinstance(node, A.FunctionCallNode)
            or call_name(node) not in self.groups
        ):
            return
        fits = fitting_overloads(self.groups[call_name(node)], node, self.scope)
        if len({_signature(function) for function in fits}) != 1:
            return
        others = [
            _signature(function)
            for function in self.groups[call_name(node)]
            if len(function.parameters) == len(node.arguments)
        ]
        arguments = list(node.arguments)
        for position, (argument, wanted) in enumerate(
            zip(node.arguments, _signature(fits[0]))
        ):
            if (
                isinstance(wanted, HubType)
                and type_spelling(wanted) is not None
                and not _is_written(fits[0].parameters[position])
                and self.is_unclear(
                    argument, wanted, {signature[position] for signature in others}
                )
            ):
                arguments[position] = call(type_spelling(wanted), [argument])
        node.arguments = node.args = arguments

    def is_unclear(self, argument, wanted, accepted):
        """Whether DXC may take another of the ``accepted`` types for ``argument`` than ``wanted``."""
        if len(accepted) == 1:
            return False
        given = _argument_type(argument, self.scope)
        if given == wanted:
            # ``2u`` is a ``uint`` in HLSL too.
            return (
                wanted.kind != "u"
                and _is_literal(argument)
                and any(
                    isinstance(other, HubType)
                    and other != wanted
                    and _is_integer(other) == _is_integer(wanted)
                    for other in accepted
                )
            )
        return given is not None


def _is_written(parameter):
    return bool(_WRITTEN & {str(q).lower() for q in parameter.qualifiers or []})


def _is_integer(type_):
    return type_.kind in "iu"


def _is_literal(node):
    """Whether ``node`` is a number, or arithmetic on numbers, to which HLSL gives no type of a certain width."""
    if isinstance(node, A.UnaryOpNode):
        return _is_literal(node.operand)
    if isinstance(node, A.BinaryOpNode):
        return _is_literal(node.left) and _is_literal(node.right)
    return isinstance(node, A.LiteralNode) and not isinstance(node.value, bool)
