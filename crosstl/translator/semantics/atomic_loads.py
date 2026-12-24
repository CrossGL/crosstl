"""Atomic loads and stores for the targets without such operations.

CrossGL's ``atomicLoad(m)`` and ``atomicStore(m, v)`` come from Metal's ``atomic_load_explicit`` and
``atomic_store_explicit``. SPIR-V, WGSL, Mojo and rust-gpu have both operations, and the GLSL and HLSL generators write
them as read-modify-write operations. Slang (HLSL's interlocked functions) and the CUDA and HIP device runtimes have
neither and their output refused the calls. :func:`lower_atomic_loads` writes them as the operations they have:
``atomicOr(m, 0)`` returns an integer without changing it, ``atomicAdd(m, -0.0)`` a float (adding ``0.0`` would turn
``-0.0`` into ``0.0``), and ``atomicExchange(m, v)`` stores a value.

A location in a read-only buffer, ``const device atomic_int* a`` in Metal, can only be loaded. GLSL, HLSL, Slang and
WGSL have no atomic operation on read-only memory, and refused such a load. No invocation of the dispatch writes the
buffer, so the plain read ``m`` has the value.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_deduction import STRUCTURED_BUFFER_TYPE_NAMES
from .hub_types import call_name, iter_functions
from .rewrite import call, child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["lower_atomic_loads"]

_WITHOUT_LOADS = frozenset({"slang", "cuda", "hip"})
_WITHOUT_READONLY_LOADS = _WITHOUT_LOADS | {
    "opengl",
    "glsl",
    "directx",
    "hlsl",
    "dx11",
    "dx12",
    "d3d11",
    "d3d12",
    "wgsl",
}
_READ_ONLY_BUFFERS = frozenset(
    name for name in STRUCTURED_BUFFER_TYPE_NAMES if not name.startswith("RW")
) - {"AppendStructuredBuffer", "ConsumeStructuredBuffer"}


def _root(expression):
    while True:
        if isinstance(expression, A.ArrayAccessNode):
            expression = expression.array_expr
        elif isinstance(expression, A.MemberAccessNode):
            expression = expression.object_expr
        else:
            return expression


class _AtomicLoads(ScopedWalker):
    def __init__(self, program, target, defined):
        super().__init__(program)
        self.reads_words = target in _WITHOUT_LOADS
        self.defined = defined
        self.rewritten = 0

    def _in_read_only_buffer(self, location):
        declared = self.scope.node_type(_root(location))
        return isinstance(declared, A.NamedType) and declared.name in _READ_ONLY_BUFFERS

    def _replacement(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return None
        name, arguments = call_name(node), list(node.arguments or [])
        if name in self.defined:
            return None
        if name == "atomicLoad" and len(arguments) == 1:
            if self._in_read_only_buffer(arguments[0]):
                return arguments[0]
            return self._load(arguments[0]) if self.reads_words else None
        if name == "atomicStore" and len(arguments) == 2 and self.reads_words:
            return call("atomicExchange", arguments)
        return None

    def _load(self, location):
        value_type = self.scope.infer(location)
        if value_type is None or value_type.lanes != 1:
            return None
        if value_type.kind == "f":
            zero = A.UnaryOpNode("-", A.LiteralNode(0.0, A.PrimitiveType("float")))
            return call("atomicAdd", [location, zero])
        if value_type.kind not in "iu":
            return None
        spelling = "uint" if value_type.kind == "u" else "int"
        return call("atomicOr", [location, A.LiteralNode(0, A.PrimitiveType(spelling))])

    def _walk(self, node):
        if isinstance(node, A.VariableNode):
            # The walker visits other nodes only, and an initializer cannot name what it declares.
            self.visit(node)
        super()._walk(node)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            replacement = self._replacement(child)
            if replacement is not None:
                if replacement.source_location is None:
                    replacement.source_location = child.source_location
                set_child(node, field, key, replacement)
                self.rewritten += 1


def lower_atomic_loads(program, target) -> int:
    """Rewrite the atomic loads and stores that ``target`` has no operation for; returns how many there were."""
    target = str(target or "").lower()
    if target not in _WITHOUT_READONLY_LOADS or not isinstance(program, A.ShaderNode):
        return 0
    defined = {
        function.name
        for function in iter_functions(program)
        if isinstance(getattr(function, "name", None), str)
    }
    walker = _AtomicLoads(program, target, defined)
    walker.run_program()
    return walker.rewritten
