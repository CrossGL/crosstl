"""Packed vectors of the variables and parameters that a Metal function declares.

``packed_float3 v[2];`` holds six ``float``, where ``float3 v[2];`` holds eight (MSL 3.2 section 2.2.3), and a
``thread packed_float3*`` steps by twelve bytes, where a ``thread float3*`` steps by sixteen. CrossGL spells both
vectors ``vec3``. The difference is seen only through an array, a pointer or a reference, so a program that has one
of them to packed vectors in thread or threadgroup memory marks its variables and parameters ``@packed``, as
:mod:`.buffer_layout_import` marks the members of structures. Metal output then declares them as the source did, and
a pointer of another type into such a variable finds its parts (:mod:`crosstl.translator.semantics.private_views`).
Buffers have their own mark, ``@buffer_layout``.
"""

from __future__ import annotations

from .array_pointers import _nodes
from .MetalAst import FunctionNode, UnaryOpNode, VariableNode

__all__ = ["MetalPackedLocals"]

_BUFFERS = frozenset({"device", "constant"})


def _declared_type(text):
    """``(type, moved)`` of a declared type: what it points or refers to, and whether it points or refers."""
    text = str(text or "").strip()
    moved = text.endswith(("*", "&"))
    while text.endswith(("*", "&")):
        text = text[:-1].rstrip()
    return text, moved


class MetalPackedLocals:
    """Which declarations of functions keep their packed vectors."""

    has_packed_vectors = False  # The unit names a packed vector type.
    keeps_packed_locals = None

    def packed_local(self, var) -> bool:
        """Whether the variable or parameter ``var`` of the current function is marked ``@packed``."""
        if not self.has_packed_vectors or self.current_function is None:
            return False
        if not self._is_packed_local(var, self.effective_metal_variable_type(var))[0]:
            return False
        if self.keeps_packed_locals is None:
            self.keeps_packed_locals = any(
                self._shows_packing(function)
                for function in _nodes(self.packed_unit)
                if isinstance(function, FunctionNode)
            )
        return self.keeps_packed_locals

    def _is_packed_local(self, var, declared):
        """Whether ``var`` holds, points at or refers to packed vectors outside buffers; and whether bytes show it."""
        if not isinstance(var, VariableNode) or _BUFFERS & set(
            self.effective_declaration_qualifiers(var)
        ):
            return False, False
        element, moved = _declared_type(self.resolve_type_alias(declared))
        if not self.metal_packed_type(element):
            return False, False
        return True, moved or bool(var.array_sizes) or element.endswith(">")

    def _shows_packing(self, function):
        """Whether ``function`` has an array of packed vectors, or a pointer or a reference to one."""
        packed, addressed = set(), set()
        for node in _nodes([function.params, function.body]):
            if isinstance(node, VariableNode):
                held, shown = self._is_packed_local(node, node.vtype)
                if shown:
                    return True
                if held:
                    packed.add(node.name)
            elif isinstance(node, UnaryOpNode) and node.op == "&":
                addressed.add(getattr(node.operand, "name", None))
        return bool(packed & addressed)
