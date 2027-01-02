"""Clip and cull distances of HLSL-style stage structures as elements of GLSL's ``gl_ClipDistance`` arrays.

``float a : SV_ClipDistance0; float2 b : SV_ClipDistance1`` fill three elements of one array, in the order of their
numbers (:mod:`..codegen.stage_distance_layout`). A structure of a tessellation or geometry stage holds them as
members. :func:`distance_writes` lists the assignments that store such members, and :func:`distance_reads` gives the
expressions that read them from ``gl_in[i]`` or ``gl_out[i]``.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.stage_distance_layout import (
    DISTANCE_BUILTINS,
    distance_layout,
    distance_semantic,
)
from ..refusals import TargetRefusal
from .stage_varyings import int_literal, literal_int, member_type, semantic, type_name

__all__ = [
    "distance_reads",
    "distance_sizes",
    "distance_slots",
    "distance_writes",
    "is_distance",
    "per_vertex_element",
    "distance_sizes_from_nodes",
]


def distance_sizes(program):
    """The size of ``gl_ClipDistance`` and ``gl_CullDistance`` by name, for each that ``program`` gives one.

    A shader declares the array again with a size, in ``gl_PerVertex`` or alone, or indexes it with constants only,
    the largest of which gives the size (GLSL 4.60 section 7.1.7).
    """
    return distance_sizes_from_nodes(program.walk())


def distance_sizes_from_nodes(nodes):
    """Read distance sizes from a walk that may also collect other stage inputs."""
    sizes = {}
    for node in nodes:
        if isinstance(node, A.ArrayAccessNode):
            array, size = node.array_expr, literal_int(node.index_expr)
            name = getattr(array, "member", None) or getattr(array, "name", None)
            size = None if size is None else size + 1
        elif isinstance(node, (A.StructMemberNode, A.VariableNode)):
            name = node.name
            declared = member_type(node) or getattr(node, "var_type", None)
            size = literal_int(getattr(declared, "size", None))
        else:
            continue
        if size is not None and str(name) in DISTANCE_BUILTINS:
            sizes[str(name)] = max(size, sizes.get(str(name), 0))
    return sizes


def is_distance(member):
    return distance_semantic(semantic(member)) is not None


def distance_slots(struct, refuse):
    """The elements of the built-in arrays that each distance member of ``struct`` holds."""
    entries = []
    for member in struct.members:
        kind, size = member_type(member), None
        if isinstance(kind, A.ArrayType):
            if kind.size is None and is_distance(member):
                refuse(
                    f"distance array '{struct.name}.{member.name}' needs a size or constant indices",
                    "system-value",
                )
            kind, size = kind.element_type, literal_int(kind.size)
            size = size or 0
        if isinstance(kind, A.VectorType):
            text = f"{type_name(kind.element_type)}{kind.size}"
        else:
            text = type_name(kind)
        entries.append((member.name, semantic(member), text, size))
    try:
        return distance_layout(entries).slots
    except TargetRefusal as error:
        refuse(str(error), "system-value")


def _element(array, index):
    return A.ArrayAccessNode(array, int_literal(index))


def distance_writes(struct, refuse):
    """``(member name, element of the built-in, part of the member)`` for each distance ``struct`` holds.

    The part is a function of the member's value, or ``None`` for all of it.
    """
    writes = []
    for slot in distance_slots(struct, refuse):
        for index in range(slot.count):
            target = _element(A.IdentifierNode(slot.builtin), slot.offset + index)
            if slot.shape == "scalar":
                part = None
            elif slot.shape == "vector":

                def part(value, index=index):
                    return A.MemberAccessNode(value, "xyzw"[index])

            else:

                def part(value, index=index):
                    return _element(value, index)

            writes.append((slot.name, target, part))
    return writes


def per_vertex_element(block, target):
    """``index -> block[index].target`` for an ``target`` of :func:`distance_writes`."""

    def element(index):
        vertex = A.ArrayAccessNode(A.IdentifierNode(block), index)
        array = A.MemberAccessNode(vertex, target.array_expr.name)
        return A.ArrayAccessNode(array, target.index_expr)

    return element


def distance_reads(struct, block, refuse):
    """``member name -> (index -> value)`` for each distance ``struct`` holds, read from ``block[index]``."""

    def source(slot):
        def read(index):
            vertex = A.ArrayAccessNode(A.IdentifierNode(block), index)
            array = A.MemberAccessNode(vertex, slot.builtin)
            if slot.shape == "array":
                return array
            parts = [_element(array, slot.offset + i) for i in range(slot.count)]
            if slot.shape == "scalar":
                return parts[0]
            return A.FunctionCallNode(A.IdentifierNode(f"vec{slot.count}"), parts)

        return read

    slots = distance_slots(struct, refuse)
    for slot in slots:
        if slot.shape == "array" and any(
            other is not slot and other.builtin == slot.builtin for other in slots
        ):
            refuse(
                f"member '{struct.name}.{slot.name}' is an array of distances beside other distances",
                "system-value",
            )
    return {slot.name: source(slot) for slot in slots}
