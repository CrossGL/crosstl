"""The types of assigned values, for passes that store a value as a word.

``p[i].f = n`` with a ``float`` member and an ``int`` value converts the value (C++ [conv.fpint], HLSL language
specification 5). Once the member is a 32-bit word, ``p[k] = asuint(n)`` would keep the bits of ``n``, so the store has
to be ``p[k] = asuint(float(n))``.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import HubType, iter_functions
from .rewrite import call
from .scoped_walk import ScopedWalker, parameter_type, program_stages

__all__ = ["declared_types", "stored_value_types", "word_value"]


def declared_types(program) -> dict:
    """The types of the program's variables and parameters by ``id`` of the declaration, before a pass changes them."""
    declarations = list(program.global_variables or [])
    for stage in program_stages(program):
        declarations.extend(getattr(stage, "local_variables", None) or [])
    for function in iter_functions(program):
        declarations.extend(getattr(function, "parameters", None) or [])
    return {id(item): parameter_type(item) for item in declarations}


class _StoredValues(ScopedWalker):
    def __init__(self, program, declared):
        self.declared = declared
        super().__init__(program)
        self.types = {}

    def declared_type(self, declaration):
        return self.declared.get(id(declaration)) or super().declared_type(declaration)

    def visit(self, node):
        if isinstance(node, A.AssignmentNode) and not isinstance(
            node.target, A.IdentifierNode
        ):
            self.types[id(node.value)] = node.value, self.scope.infer(node.value)


def stored_value_types(program, declared) -> dict:
    """Every value assigned to a member or an element and its inferred type, or ``None``, by ``id`` of the value.

    The value is kept so that its ``id`` stays its own.
    ``declared`` is the result of :func:`declared_types`.
    """
    values = _StoredValues(program, declared)
    values.run_program()
    return values.types


def word_value(kind, value, value_type: HubType | None, operand=False):
    """``value`` as the 32-bit ``float`` or ``int`` that ``kind`` (``f`` or ``i``) stores.

    ``operand`` says that ``value`` is the result of a compound assignment whose right operand has ``value_type``. A
    value of an unknown type and one that has the bits of its conversion, as an ``int`` and a ``uint`` do, stay.
    """
    if kind not in ("f", "i") or value_type is None or value_type.lanes != 1:
        return value
    is_float = value_type.kind == "f"
    if value_type.bits == 32 and is_float == (kind == "f"):
        return value
    if operand and not is_float and (kind == "f" or value_type.bits <= 32):
        return value
    return call("float" if kind == "f" else "int", [value])
