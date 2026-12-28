"""Conversions of a registered structure, MLX's ``complex64_t``, to one number.

``static_cast<U>(value)`` with a complex number calls its conversion operator, which gives the real part. In a function
template the call reaches CrossGL as ``U(value)``, and only the instance shows that ``value`` is a structure. Metal,
HLSL and GLSL output write the real part themselves; the others passed the structure to the constructor of a number.

:func:`convert_registered_structures` reads the member that such a conversion gives (:mod:`..structure_conversions`).
"""

from __future__ import annotations

from .. import ast as A
from ..structure_conversions import (
    StructureFieldValue,
    registered_structure_conversion_for_identity,
)
from .hub_types import call_name, type_from_node
from .scoped_walk import ScopedWalker

__all__ = ["convert_registered_structures"]

_OWN_CONVERSIONS = frozenset(
    {"metal", "directx", "hlsl", "opengl", "glsl", "webgl", "gles", "essl"}
)
_BFLOATS = frozenset({"bfloat", "bfloat16", "bfloat16_t"})


class _Conversions(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or len(node.arguments or []) != 1:
            return
        name = call_name(node)
        if not name or name in self.scope.functions:
            return
        result = type_from_node(A.NamedType(str(name)))
        if name not in _BFLOATS and (result is None or result.lanes != 1):
            return
        value = node.arguments[0]
        given = getattr(self.scope.node_type(value), "name", None)
        contract = registered_structure_conversion_for_identity(given)
        if contract is None:
            return
        member = next(
            field.name
            for field in contract.fields
            if field.scalar_value is StructureFieldValue.CONVERTED_SOURCE
        )
        node.arguments[0] = A.MemberAccessNode(value, member)


def convert_registered_structures(program, target) -> None:
    """Write the conversions of registered structures to numbers as reads of the member that gives the number."""
    if str(target or "").lower() in _OWN_CONVERSIONS or not isinstance(
        program, A.ShaderNode
    ):
        return
    _Conversions(program).run_program()
