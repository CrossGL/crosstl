"""Metal pointers to three-component vectors that a cast makes from other memory.

``device float3*`` steps 16 bytes and ``device packed_float3*`` 12 (MSL 3.2 sections 2.2 and 2.2.3), and CrossGL
spells both ``vec3*``. A buffer says which one it holds, through its layout, but ``(device packed_float3*)(d + 1)`` on
a ``device float* d`` has no buffer of vectors behind it. The Metal writer then stepped 16 bytes for either type, and
HLSL and GLSL output refused the pointer or stepped 12.

:mod:`.array_pointers` reads such a pointer as one to rows of four or three scalars, of which the vector is the first
three. This module says which pointers and casts those are.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from .MetalAst import (
    AssignmentNode,
    BinaryOpNode,
    CastNode,
    TernaryOpNode,
    UnaryOpNode,
    VariableNode,
    VectorConstructorNode,
)

__all__ = [
    "RowVector",
    "cast_vector",
    "component_lanes",
    "pointer_root",
    "pointer_values",
    "pointer_vector",
    "scalar_view_names",
]

_THREE = re.compile(
    r"^(?:(?:metal|simd)::)?(?P<packed>packed_)?(?P<scalar>float|half|int|uint|short|ushort|char|uchar)3\s*\*$"
)
_GENERIC = re.compile(
    r"^(?:metal::)?(?P<packed>packed_)?vec\s*<\s*(?P<scalar>float|half|int|uint|short|ushort|char|uchar)\s*,\s*3\s*>\s*\*$"
)
_BUFFER_SPACES = frozenset({"device", "constant", "threadgroup"})
_LANES = {"x": 0, "y": 1, "z": 2, "r": 0, "g": 1, "b": 2}


class RowVector(NamedTuple):
    """The three-component vector at the start of each row."""

    scalar: str
    packed: bool

    @property
    def extents(self):
        return ("3",) if self.packed else ("4",)

    def value(self, elements):
        """The vector of ``elements``, or the scalar when there is one."""
        if len(elements) == 1:
            return elements[0]
        name = f"{self.scalar}{len(elements)}"
        return VectorConstructorNode(name, list(elements))


def pointer_vector(vtype, qualifiers):
    """The :class:`RowVector` of a pointer into buffer or threadgroup memory, or ``None``."""
    text = str(vtype or "").strip()
    match = _THREE.match(text) or _GENERIC.match(text)
    if match is None or not _BUFFER_SPACES & {str(word) for word in qualifiers or ()}:
        return None
    return RowVector(match["scalar"], bool(match["packed"]))


def pointer_root(node):
    """The declared name a pointer value is made from by arithmetic and addresses of elements, or ``None``."""
    while True:
        if isinstance(node, BinaryOpNode):
            node = node.left
        elif isinstance(node, UnaryOpNode) and node.op == "&":
            node = getattr(node.operand, "array", None)
        elif isinstance(node, VariableNode):
            return node.name
        else:
            return None


def cast_vector(node, vectors):
    """The :class:`RowVector` that ``node`` casts other memory to, or ``None``.

    ``vectors`` are those of the declared pointers. A cast that only changes the qualifiers of one keeps its type.
    """
    if not isinstance(node, CastNode):
        return None
    vector = pointer_vector(node.target_type, node.qualifiers)
    if vector is None or vectors.get(pointer_root(node.expression)) == vector:
        return None
    return vector


def pointer_values(node):
    """The operands that the pointer ``node``, a choice or a sum, can come from."""
    if isinstance(node, TernaryOpNode):
        yield from pointer_values(node.true_expr)
        yield from pointer_values(node.false_expr)
    elif isinstance(node, BinaryOpNode):
        yield from pointer_values(node.left)
        yield from pointer_values(node.right)
    else:
        yield node


def scalar_view_names(nodes, vectors, parameters=()):
    """The local pointers of ``vectors`` that take a cast of other memory, directly or from one another.

    ``parameters`` are others that have to be one.
    """
    values = {}
    for node in nodes:
        if isinstance(node, AssignmentNode) and node.operator == "=":
            if isinstance(node.left, VariableNode) and node.left.name in vectors:
                values.setdefault(node.left.name, []).extend(pointer_values(node.right))
    names = set(parameters)
    while True:
        found = {
            name
            for name, sources in values.items()
            if name not in names
            and any(
                cast_vector(source, vectors) is not None
                or (isinstance(source, VariableNode) and source.name in names)
                for source in sources
            )
        }
        if not found:
            return names
        names |= found


def component_lanes(member):
    """The elements a swizzle of the vector selects, or ``None``."""
    if not member or not set(member) <= set(_LANES):
        return None
    return [_LANES[letter] for letter in member]
