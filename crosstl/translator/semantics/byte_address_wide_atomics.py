"""64-bit interlocked members of an HLSL byte-address buffer in the outputs that have no such buffer method.

Shader Model 6.6 gives ``RWByteAddressBuffer`` atomics on a 64-bit word, ``Vis.InterlockedMax64(address, value, old)``
(visibility buffers keep a depth and a triangle that way). HLSL and Slang output keep the member. The other outputs hold
the buffer as 32-bit words, on which no 64-bit atomic works, so :func:`lower_byte_address_wide_atomics` writes the
operation on the element of a 64-bit view of the same memory:

.. code-block:: glsl

    old = atomicMax(Vis_uint64_t[8u >> 3u], value);

- GLSL and SPIR-V output declare the view as a second buffer at the buffer's binding (:mod:`.aliased_buffers`).
- CUDA and HIP output read it through a pointer, ``((device uint64_t*)Vis)[8u >> 3u]``. Their atomics take a pointer,
  so the 32-bit ones, ``atomicOr(Vis, address, value)``, are written the same way.

The type of the value chooses the signed or unsigned operation. A buffer that a function receives as a parameter keeps
its members, which the generators refuse.
"""

from __future__ import annotations

import copy

from .. import ast as A
from .aliased_buffers import ALIASED, is_aliased_buffer
from .declaration_scopes import FreshNames
from .hub_types import INT32, UINT32, HubType, call_name
from .rewrite import call, child_slots, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_byte_address_wide_atomics"]

_DECLARED_VIEWS = frozenset({"opengl", "glsl", "vulkan", "spirv"})
_POINTER_VIEWS = frozenset({"cuda", "hip"})
# The operation and how many values it takes after the address.
_OPERATIONS = {
    "InterlockedAdd64": ("atomicAdd", 1),
    "InterlockedAnd64": ("atomicAnd", 1),
    "InterlockedCompareExchange64": ("atomicCompSwap", 2),
    "InterlockedCompareStore64": ("atomicCompSwap", 2),
    "InterlockedExchange64": ("atomicExchange", 1),
    "InterlockedMax64": ("atomicMax", 1),
    "InterlockedMin64": ("atomicMin", 1),
    "InterlockedOr64": ("atomicOr", 1),
    "InterlockedXor64": ("atomicXor", 1),
}
_UNSIGNED = HubType("u", 64)
_SIGNED = HubType("i", 64)
_NAMES = {
    _UNSIGNED: "uint64_t",
    _SIGNED: "int64_t",
    UINT32: "uint",
    INT32: "int",
}
# The 32-bit operations as the HLSL importer writes them, with the buffer and the address first.
_WORD_OPERATIONS = {
    "atomicAdd": 3,
    "atomicAnd": 3,
    "atomicCompareExchange": 4,
    "atomicExchange": 3,
    "atomicMax": 3,
    "atomicMin": 3,
    "atomicOr": 3,
    "atomicXor": 3,
}


def lower_byte_address_wide_atomics(program, target) -> int:
    """Write the atomics of the byte-address buffers of ``program`` that ``target`` lacks; returns their count."""
    if target not in _DECLARED_VIEWS | _POINTER_VIEWS:
        return 0
    if not isinstance(program, A.ShaderNode):
        return 0
    buffers = {
        variable.name: variable
        for variable in getattr(program, "global_variables", None) or []
        if getattr(getattr(variable, "var_type", None), "name", None)
        in ("RWByteAddressBuffer", "RasterizerOrderedByteAddressBuffer")
    }
    if not buffers:
        return 0
    walker = _Lowering(program, target, buffers)
    walker.run_program()
    return walker.count


class _Lowering(ScopedWalker):
    def __init__(self, program, target, buffers):
        super().__init__(program)
        self.target, self.buffers = target, buffers
        self.names = None
        self.views = {}
        self.count = 0

    def visit(self, node):
        for field, key in list(child_slots(node)):
            child = get_child(node, field, key)
            written = self.operation(child) or self.word_operation(child)
            if written is not None:
                set_child(node, field, key, written)
                self.count += 1

    def operation(self, node):
        """The assignment or call that does what the member call ``node`` does, or ``None`` for another node."""
        member = getattr(node, "function", None)
        if not (
            isinstance(node, A.FunctionCallNode)
            and isinstance(member, A.MemberAccessNode)
            and member.member in _OPERATIONS
            and isinstance(member.object_expr, A.IdentifierNode)
        ):
            return None
        buffer = self.global_buffer(member.object_expr)
        if buffer is None:
            return None
        name, count = _OPERATIONS[member.member]
        address, *values = node.arguments
        if len(values) not in (count, count + 1):
            return None
        kinds = {getattr(self.scope.infer(value), "kind", None) for value in values}
        kind = _SIGNED if kinds == {"i"} else _UNSIGNED
        element = self.element(buffer, kind, address)
        operands = [self.converted(value, kind) for value in values[:count]]
        done = call(name, [element, *operands])
        if len(values) == count:
            return done
        original = values[count]
        found = self.scope.infer(original)
        if found is not None and found != kind:
            done = call(_NAMES.get(found, "uint64_t"), [done])
        return A.AssignmentNode(original, done)

    def word_operation(self, node):
        """The 32-bit atomic ``node`` on a pointer to the buffer's word, or ``None``."""
        if self.target not in _POINTER_VIEWS or not isinstance(
            node, A.FunctionCallNode
        ):
            return None
        name = call_name(node)
        if len(node.arguments or []) != _WORD_OPERATIONS.get(name):
            return None
        buffer = self.global_buffer(node.arguments[0])
        if buffer is None:
            return None
        address, *values = node.arguments[1:]
        ordered = name in ("atomicMax", "atomicMin")
        signed = ordered and self.scope.infer(values[0]) == INT32
        kind = INT32 if signed else UINT32
        operands = [self.converted(value, kind) for value in values]
        return call(name, [self.element(buffer, kind, address), *operands])

    def global_buffer(self, node):
        """The byte-address buffer that ``node`` names at module scope, or ``None``."""
        buffer = self.buffers.get(getattr(node, "name", None))
        if (
            buffer is None
            or not isinstance(node, A.IdentifierNode)
            or self.scope.lookup(node.name) is not buffer.var_type
        ):
            return None
        return buffer

    def element(self, buffer, kind, address):
        shift = A.LiteralNode(3 if kind.bits == 64 else 2, A.PrimitiveType("uint"))
        index = A.BinaryOpNode(call("uint", [address]), ">>", shift)
        return A.ArrayAccessNode(self.view(buffer, kind), index)

    def converted(self, value, kind):
        return value if self.scope.infer(value) == kind else call(_NAMES[kind], [value])

    def view(self, buffer, kind):
        element = A.PrimitiveType(_NAMES[kind])
        if self.target in _POINTER_VIEWS:
            pointer = A.PointerType(element, address_space="device")
            return A.PointerReinterpretNode(A.IdentifierNode(buffer.name), pointer)
        view = self.views.get((buffer.name, kind))
        if view is None:
            view = self.views[buffer.name, kind] = self.declare_view(
                buffer, kind, element
            )
        return A.IdentifierNode(view.name)

    def declare_view(self, buffer, kind, element):
        """A second declaration of ``buffer`` with 64-bit elements at the same binding."""
        if self.names is None:
            self.names = FreshNames(self.program)
        if not is_aliased_buffer(buffer):
            buffer.attributes = [
                *(buffer.attributes or []),
                A.AttributeNode(ALIASED, []),
            ]
        view = copy.copy(buffer)
        view.name = self.names.fresh(f"{buffer.name}_{_NAMES[kind]}")
        view.attributes = copy.deepcopy(buffer.attributes)
        view.var_type = view.vtype = A.NamedType("RWStructuredBuffer", [element])
        variables = self.program.global_variables
        variables.insert(variables.index(buffer) + 1, view)
        return view
