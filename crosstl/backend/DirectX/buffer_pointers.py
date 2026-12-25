"""DXC's typed device pointers, ``vk::BufferPointer<T, alignment>``, as 64-bit addresses.

A buffer pointer is an address with the type of what it points at. Everything a program does with one but ``Get()``
is defined through ``uint64_t`` (HLSL proposal 0010, "vk::BufferPointer"), so pointers become ``uint64_t`` and each
``p.Get()`` names the type where it is used: ``vk::BufferPointer<Node, 16>(p).Get()``. DXC compiles that form too, and
the other targets rewrite it (``translator/semantics/raw_buffer_access.py``).
"""

from __future__ import annotations

import re

from ..common_ast import CastNode, FunctionCallNode, MemberAccessNode
from .function_templates import TemplateParameter, split_template_arguments

__all__ = [
    "is_buffer_pointer",
    "pointed_type",
    "pointer_cast_type",
    "pointer_read",
    "type_pointer_reads",
    "write_pointers_as_addresses",
]

_POINTER = re.compile(r"\s*vk\s*::\s*BufferPointer\s*<(.*)>\s*", re.S)
_CAST = re.compile(
    r"\s*vk\s*::\s*(?:static|reinterpret)_pointer_cast\s*<(.*)>\s*", re.S
)
_ADDRESS = "uint64_t"


def pointed_type(type_name):
    """``T`` of ``vk::BufferPointer<T, alignment>``, ``None`` for another type."""
    match = _POINTER.fullmatch(str(type_name or ""))
    return split_template_arguments(match[1])[0] if match is not None else None


def is_buffer_pointer(type_name):
    return pointed_type(type_name) is not None


def pointer_read(expr):
    """``(type, address)`` of ``vk::BufferPointer<T>(address).Get()``, ``None`` for another expression."""
    callee = getattr(expr, "name", None)
    if not isinstance(callee, MemberAccessNode) or callee.member != "Get":
        return None
    pointed = pointed_type(getattr(callee.object, "name", None))
    return (pointed, callee.object.args[0]) if pointed is not None else None


def pointer_cast_type(name):
    """The pointer type that ``vk::static_pointer_cast<T>`` or ``vk::reinterpret_pointer_cast<T>`` gives."""
    match = _CAST.fullmatch(str(name or ""))
    return f"vk::BufferPointer<{match[1].strip()}>" if match is not None else None


def type_pointer_reads(call, owner):
    """Spell the pointer type ``owner`` in the ``p.Get()`` of ``call``, in place."""
    callee = call.name
    if callee.member == "Get" and is_buffer_pointer(owner):
        callee.object = FunctionCallNode(str(owner), [callee.object])


def write_pointers_as_addresses(ast, canonical):
    """Replace each pointer type of ``ast`` by ``uint64_t``, but those that spell a ``Get()``, in place.

    ``canonical(type)`` expands the aliases of a type.
    """
    typedefs = getattr(ast, "typedefs", None) or []
    pointers = {
        alias.name for alias in typedefs if is_buffer_pointer(canonical(alias.name))
    }
    ast.typedefs = [alias for alias in typedefs if alias.name not in pointers]
    _Addresses(pointers).visit(ast)


class _Addresses:
    def __init__(self, aliases):
        self.aliases = aliases
        self.seen = set()

    def is_pointer(self, text):
        return isinstance(text, str) and (
            text.strip() in self.aliases or is_buffer_pointer(text)
        )

    def visit(self, node):
        if isinstance(node, str):
            return _ADDRESS if self.is_pointer(node) else node
        if isinstance(node, list):
            node[:] = [self.visit(item) for item in node]
            return node
        if isinstance(node, tuple):
            return tuple(self.visit(item) for item in node)
        if not hasattr(node, "__dict__") or isinstance(node, (int, TemplateParameter)):
            return node
        if id(node) in self.seen:
            return node
        if pointer_read(node) is not None:
            self.visit(node.name.object.args)
            return node
        if isinstance(node, FunctionCallNode):
            callee = node.name
            if len(node.args) == 1 and (
                self.is_pointer(callee) or pointer_cast_type(callee) is not None
            ):
                node = CastNode(_ADDRESS, node.args[0])
        self.seen.add(id(node))
        for name, item in list(vars(node).items()):
            if name not in ("parent", "template_parameters") and item is not None:
                setattr(node, name, self.visit(item))
        return node
