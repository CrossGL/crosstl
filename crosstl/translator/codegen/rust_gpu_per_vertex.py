"""The per-vertex built-ins of geometry and tessellation stages, as rust-gpu entry parameters.

GLSL reads the built-in values of each input vertex as members of an array of blocks, ``gl_in[i].gl_Position``, and a
tessellation control stage writes its own vertex's as ``gl_out[gl_InvocationID].gl_Position`` (GLSL 4.60, section
7.1.2 and 7.1.4). rust-gpu declares each as an array of its own, ``#[spirv(position)] gl_in_position: [Vec4; 3]``.
:func:`lower_per_vertex_builtins` rewrites the accesses to elements of such arrays, and
:func:`per_vertex_builtins` lists the arrays with their built-in and element type. A member with no array here
(``gl_ClipDistance``) and a use of the whole block stay as written, and the generator refuses the block by name.
"""

from __future__ import annotations

import copy

from ..ast import ArrayAccessNode, IdentifierNode, MemberAccessNode
from .ast_walk import walk_ast_values

__all__ = [
    "lower_per_vertex_builtins",
    "per_vertex_builtin_type",
    "per_vertex_builtins",
]

_MEMBERS = {
    "gl_Position": ("position", "vec4"),
    "gl_PointSize": ("point_size", "float"),
}
_BLOCKS = ("gl_in", "gl_out")
_STAGES = frozenset({"geometry", "tessellation_control", "tessellation_evaluation"})


def _array_name(block, member):
    return f"{block}_{_MEMBERS[member][0]}"


def per_vertex_builtin_type(member, count):
    """The Rust entry attribute and array type for one per-vertex built-in."""
    builtin, element = _MEMBERS[member]
    return builtin, f"{element}[{count}]"


def per_vertex_builtins(block, count):
    """``{array name: (rust-gpu built-in, CrossGL type)}`` of ``block``'s members with ``count`` vertices."""
    return {
        _array_name(block, member): per_vertex_builtin_type(member, count)
        for member in _MEMBERS
    }


def _block_access(node):
    """``(block, index)`` of ``gl_in[index]`` or ``gl_out[index]``, else ``None``."""
    if not isinstance(node, ArrayAccessNode):
        return None
    name = getattr(node.array_expr, "name", None)
    if not isinstance(node.array_expr, IdentifierNode) or name not in _BLOCKS:
        return None
    return name, node.index_expr


def _accesses(ast):
    return [
        node
        for node in walk_ast_values(ast)
        if isinstance(node, MemberAccessNode)
        and node.member in _MEMBERS
        and _block_access(node.object_expr) is not None
    ]


def lower_per_vertex_builtins(ast, stage_names):
    """``ast`` with its ``gl_in[i].gl_Position`` accesses as elements of ``gl_in_position``, on a copy when it has any."""
    if not stage_names & _STAGES or not _accesses(ast):
        return ast
    ast = copy.deepcopy(ast)
    for node in _accesses(ast):
        block, index = _block_access(node.object_expr)
        element = ArrayAccessNode(
            IdentifierNode(_array_name(block, node.member)), index
        )
        node.__class__ = ArrayAccessNode
        node.__dict__.clear()
        node.__dict__.update(element.__dict__)
    return ast
