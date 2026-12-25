"""Structured buffers whose element is an array, for targets that cannot name an array type in a template argument.

``StructuredBuffer<vec2[2]>``, which a rust-gpu ``&[[Vec2; 2]]`` is read as, holds rows of two vectors. MSL and CUDA C++
declare a buffer as a pointer to its element, and neither has a pointer declarator for an unnamed array element that the
generators write. :func:`wrap_array_elements` gives the element a structure,

    struct cgl_elements_vec2_2 { vec2[2] elements; };
    StructuredBuffer<cgl_elements_vec2_2> rows;

and reads ``rows[i]`` as ``rows[i].elements``. The structure has the size, the alignment and the stride of the array in
every layout CrossGL has except std140, which no structured buffer uses.
"""

from __future__ import annotations

import re

from .. import ast as A
from .declared_types import _nodes
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["TARGETS", "wrap_array_elements"]

TARGETS = frozenset({"metal", "cuda", "hip"})
_BUFFERS = frozenset({"StructuredBuffer", "RWStructuredBuffer"})
_MEMBER = "elements"


def _holds_arrays(type_node) -> bool:
    """Whether ``type_node`` is such a buffer. An array whose size is text, as OpenCL C's ``float8`` has, is a value type."""
    arguments = getattr(type_node, "generic_args", None) or ()
    return (
        isinstance(type_node, A.NamedType)
        and type_node.name in _BUFFERS
        and len(arguments) == 1
        and isinstance(arguments[0], A.ArrayType)
        and isinstance(arguments[0].size, A.ASTNode)
    )


class _ElementWalker(ScopedWalker):
    def _walk(self, node):
        super()._walk(node)
        if node is None or isinstance(node, (A.FunctionNode, A.StructNode)):
            return
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            if self._reads_element(child):
                set_child(node, field, key, A.MemberAccessNode(child, _MEMBER))

    def _reads_element(self, node) -> bool:
        if isinstance(node, A.ArrayAccessNode):
            buffer = node.array_expr
        elif (
            isinstance(node, A.FunctionCallNode)
            and getattr(node.function, "name", node.function) == "buffer_load"
            and len(node.arguments) == 2
        ):
            buffer = node.arguments[0]
        else:
            return False
        return isinstance(buffer, A.IdentifierNode) and _holds_arrays(
            self.scope.lookup(buffer.name)
        )


def wrap_array_elements(program, target) -> None:
    """Give each array element of a structured buffer a structure, in place, for the targets that need it."""
    if str(target or "").lower() not in TARGETS or not isinstance(
        program, A.ShaderNode
    ):
        return
    types = [node for node in _nodes(program) if _holds_arrays(node)]
    if not types:
        return
    _ElementWalker(program).run_program()
    names = {getattr(struct, "name", None) for struct in program.structs}
    declared = {}
    for buffer in types:
        element = buffer.generic_args[0]
        key = repr(element)
        if key not in declared:
            stem = "cgl_elements_" + _spelled(element)
            name = stem
            while name in names:
                name += "_"
            names.add(name)
            declared[key] = name
            program.structs.append(
                A.StructNode(name, [A.StructMemberNode(_MEMBER, element)])
            )
        buffer.generic_args[0] = A.NamedType(declared[key])


def _spelled(type_node) -> str:
    """A name fragment for ``type_node``, such as ``vec2_2`` for ``vec2[2]``."""
    if isinstance(type_node, A.ArrayType):
        size = getattr(type_node.size, "value", None)
        size = getattr(type_node.size, "name", "n") if size is None else size
        return f"{_spelled(type_node.element_type)}_{size}"
    if isinstance(type_node, A.VectorType):
        return f"{_spelled(type_node.element_type)}{type_node.size}"
    return re.sub(r"\W+", "_", str(getattr(type_node, "name", "") or "matrix"))
