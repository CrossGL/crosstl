"""``auto [q, r] = divide(a, b);`` of Metal 4 as one declaration for each name ([dcl.struct.bind]).

The names stand for the members of a structure in their order, the lanes of a vector or the elements of an array. The
parser does not know the type of the object, so it declares each name with a :class:`BindingPartNode`, and
:func:`resolve_binding_part` writes the member or the element once the reader knows it. A binding by value copies the
parts, and one by reference refers to the object itself: ``thread auto &[x, y] = p;`` declares
``thread auto &x = p.x;``. An object whose parts are not known is refused.
"""

from __future__ import annotations

import re

from ..common_ast import ASTNode
from .MetalAst import ArrayAccessNode, MemberAccessNode

__all__ = ["BindingPartNode", "MetalStructuredBindingError", "resolve_binding_part"]

_VECTOR = re.compile(r"(?:packed_)?[a-z]+([234])")
_ARRAY = re.compile(r"[^\[\]]+\[\s*(\d+)\s*\](?:\[[^\[\]]*\])*")


class MetalStructuredBindingError(ValueError):
    """A structured binding of an object whose parts the reader does not know, or that has another number of them."""

    project_diagnostic_code = "project.translate.metal-structured-binding"
    missing_capabilities = ["metal.structured-binding"]


class BindingPartNode(ASTNode):
    """The part at ``index`` of the ``count`` parts of an object."""

    def __init__(self, object_expr, index, count):
        self.object_expr = object_expr
        self.index = index
        self.count = count

    def __repr__(self):
        return f"BindingPartNode({self.object_expr}, {self.index} of {self.count})"


def _parts(converter, metal_type, value):
    """How many parts a ``value`` of the type ``metal_type`` has and what reads the one at an index, or ``None``."""
    members = converter.struct_member_types.get(metal_type)
    if members is not None:
        names = list(members)
        return len(names), lambda index: MemberAccessNode(value, names[index])
    array = _ARRAY.fullmatch(metal_type)
    standard = converter.metal_array_type_parts(metal_type)
    count = array.group(1) if array else standard[1] if standard else None
    if count is not None and str(count).isdigit():
        return int(count), lambda index: ArrayAccessNode(value, str(index))
    vector = _VECTOR.fullmatch(metal_type)
    if vector and converter.metal_small_vector_type_parts(metal_type) is not None:
        return int(vector.group(1)), lambda index: MemberAccessNode(
            value, "xyzw"[index]
        )
    return None


def resolve_binding_part(converter, part):
    """The member or the element of the object that ``part`` stands for."""
    found = converter.expression_metal_type(part.object_expr)
    metal_type = converter.normalized_metal_type(
        converter.resolve_type_alias(str(found or ""))
    )
    known = _parts(converter, metal_type, part.object_expr) if metal_type else None
    if known is None:
        raise MetalStructuredBindingError(
            f"Metal binds {part.count} names to the parts of an object of the type '{metal_type or 'unknown'}', whose "
            "members the reader does not know"
        )
    count, access = known
    if count != part.count:
        raise MetalStructuredBindingError(
            f"Metal binds {part.count} names to an object of the type '{metal_type}', which has {count} parts"
        )
    return access(part.index)
