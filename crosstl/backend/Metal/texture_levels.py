"""Reads and writes of one mipmap level of a Metal texture declared with an access qualifier.

``texture2d<half, access::read> t`` holds every level of the texture it is bound to, and ``t.read(p, level)`` and
``t.get_width(level)`` select one (MSL 3.2 section 6.12.3). CrossGL gives a texture with an access qualifier the type
``image2D``, whose ``imageLoad``, ``imageStore`` and ``imageSize`` take no level, because the storage images of Vulkan,
OpenGL, Direct3D and WebGPU hold one level. The import dropped the level, so the program read level 0.

A texture that a shader only reads is as well a sampled texture. In a program that reads a level of one, the import
declares each ``access::read`` texture as ``texture2D``, read with ``texelFetch(t, p, level)``. A write to a level
other than 0 is refused: the host has to bind that level by itself.
"""

from __future__ import annotations

import re

from ..common_ast import ArrayAccessNode, MemberAccessNode, MethodCallNode, VariableNode
from .array_pointers import _read_nodes

__all__ = ["reads_texture_levels", "selects_level"]

_READ_ACCESS = re.compile(r"\b(texture[123]d(?:_array)?)\s*<[^<>]*\baccess::read\b")
_ZERO = re.compile(r"0[uU]?")


def selects_level(arguments, position) -> bool:
    """Whether the argument at ``position`` names a level that may not be 0."""
    return len(arguments) > position and not _ZERO.fullmatch(
        str(arguments[position]).strip()
    )


def _receiver_name(node):
    while isinstance(node, ArrayAccessNode):
        node = node.array
    if isinstance(node, MemberAccessNode):
        return node.member
    return getattr(node, "name", None)


def _level_position(method, textures):
    """The position of the level among the arguments of ``method``, for a texture of one of the types ``textures``."""
    if method in {"get_width", "get_height", "get_depth"}:
        return 0
    if method == "read":
        return 2 if any(name.endswith("_array") for name in textures) else 1
    return None


def reads_texture_levels(ast) -> bool:
    """Whether ``ast`` reads a level of a texture it declares with ``access::read``."""
    declared, calls = {}, []
    for node in _read_nodes(ast):
        if isinstance(node, VariableNode) and node.name:
            match = _READ_ACCESS.search(str(node.vtype or ""))
            if match:
                declared.setdefault(node.name, set()).add(match.group(1))
        elif isinstance(node, MethodCallNode) and node.args:
            calls.append(node)
    if not declared:
        return False
    for node in calls:
        textures = declared.get(_receiver_name(node.object))
        if textures:
            position = _level_position(node.method, textures)
            if position is not None and selects_level(node.args, position):
                return True
    return False
