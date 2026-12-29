"""``k(1.0)`` where ``k`` is overloaded, for HLSL.

An HLSL literal without a suffix has a type of its own, a literal float or literal integer, which converts equally well
to several scalar types. With ``k(int)`` and ``k(float)`` declared, DXC calls ``k(1.0)`` ambiguous, and an operation on
literals (``-1.0``, ``2.0 * 3.0``) stays a literal. In CrossGL, as in GLSL, C++ and Metal, ``1.0`` is a ``float`` and
``1`` an ``int``. :func:`type_literal_arguments` writes that type around such an argument, ``k(float(1.0))``, where
functions of one name take different scalars in its place.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import FLOAT32, INT32, call_name, iter_functions, type_from_node
from .rewrite import call
from .scoped_walk import ScopedWalker, parameter_type

__all__ = ["type_literal_arguments"]

_HLSL = frozenset({"directx", "hlsl"})
_TYPES = {FLOAT32: "float", INT32: "int"}


class _Arguments(ScopedWalker):
    def __init__(self, program, places):
        super().__init__(program)
        self.places = places
        self.changed = 0

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        arguments = node.arguments or []
        for index in self.places.get((call_name(node), len(arguments)), ()):
            if not _is_literal(arguments[index]):
                continue
            name = _TYPES.get(self.scope.infer(arguments[index]))
            if name is not None:
                arguments[index] = call(name, [arguments[index]])
                self.changed += 1


def _is_literal(node):
    """Whether HLSL gives ``node`` a literal type."""
    if isinstance(node, A.LiteralNode):
        return isinstance(node.value, (int, float)) and not isinstance(node.value, bool)
    if isinstance(node, A.UnaryOpNode):
        return node.op in ("-", "+", "~") and _is_literal(node.operand)
    if isinstance(node, A.BinaryOpNode):
        return _is_literal(node.left) and _is_literal(node.right)
    if isinstance(node, A.TernaryOpNode):
        return _is_literal(node.true_expr) and _is_literal(node.false_expr)
    return False


def type_literal_arguments(program, source, target) -> int:
    """Give literal arguments of overloaded functions their CrossGL type; returns how many."""
    if target not in _HLSL or source in _HLSL or not isinstance(program, A.ShaderNode):
        return 0
    walker = _Arguments(program, _ambiguous_places(program))
    if walker.places:
        walker.run_program()
    return walker.changed


def _ambiguous_places(program):
    """The arguments of a call, by function name and number of arguments, that several scalar types fit."""
    scalars = {}
    for function in iter_functions(program):
        parameters = function.parameters or []
        places = scalars.setdefault(
            (function.name, len(parameters)), [set() for _ in parameters]
        )
        for types, parameter in zip(places, parameters):
            value = type_from_node(parameter_type(parameter))
            if value is not None and value.lanes == 1:
                types.add(value)
    found = {
        key: [index for index, types in enumerate(places) if len(types) > 1]
        for key, places in scalars.items()
    }
    return {key: indexes for key, indexes in found.items() if indexes}
