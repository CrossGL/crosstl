"""``atomicSub(memory, value)`` for the targets that only add.

WGSL, CUDA and HIP have an atomic subtraction, and Rust's and Mojo's atomics too. GLSL, SPIR-V output, HLSL, Slang,
Metal output and OpenCL C output add the negated value. Integer addition wraps around in all of them, so the stored and
the returned values are the same, also for unsigned integers.

Of floats, ``a - b`` is ``a + (-b)`` too, and that is how they are written where the output has no function of its own.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, element_type_node, type_from_node
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["add_negated_floats", "lower_atomic_subtraction"]

_SUBTRACT = "atomicSub"
_KEEPS = frozenset({"wgsl", "webgpu", "cuda", "hip", "rust", "mojo", "cgl", "crossgl"})
_NEGATIVE = {
    ("i", 32): "int",
    ("u", 32): "uint",
    ("i", 64): "int64_t",
    ("u", 64): "uint64_t",
}
_KEEPS_FLOATS = frozenset({"wgsl", "webgpu", "cgl", "crossgl"})
# These define a helper that subtracts 32-bit floats.
_KEEPS_SINGLES = frozenset({"cuda", "hip"})


class _FloatSubtractions(ScopedWalker):
    def __init__(self, program, *, singles):
        super().__init__(program)
        self.singles = singles

    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or call_name(node) != _SUBTRACT:
            return
        if _SUBTRACT in self.scope.functions or len(node.arguments or []) != 2:
            return
        held = type_from_node(self.memory_type(node.arguments[0]))
        if held is None or held.kind != "f" or (held.bits != 64 and not self.singles):
            return
        node.function = node.name = A.IdentifierNode("atomicAdd")
        node.arguments[1] = A.UnaryOpNode("-", node.arguments[1])

    def memory_type(self, memory):
        """The type node of what the first argument of an atomic names or points to, or ``None``."""
        if isinstance(memory, A.UnaryOpNode) and memory.operator == "&":
            return self.scope.node_type(memory.operand)
        if isinstance(memory, A.TernaryOpNode):
            return self.memory_type(memory.true_expr)
        found = self.scope.node_type(memory)
        return element_type_node(found) or found


class _Subtractions(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode) or call_name(node) != _SUBTRACT:
            return
        if _SUBTRACT in self.scope.functions or len(node.arguments or []) != 2:
            return
        memory, value = node.arguments
        held = self.scope.infer(memory)
        kind = _NEGATIVE.get((held.kind, held.bits)) if held is not None else None
        if kind is None:
            return
        if kind != "int":
            value = call(kind, [value])
        negated = A.UnaryOpNode("-", value)
        if held.kind == "u":
            zero = A.LiteralNode(0, A.PrimitiveType("uint"))
            zero = zero if held.bits == 32 else call(kind, [zero])
            negated = A.BinaryOpNode(zero, "-", value)
        function = A.IdentifierNode("atomicAdd")
        node.function = node.name = function
        node.arguments[1] = negated


def lower_atomic_subtraction(program, target) -> None:
    """Write the integer ``atomicSub`` calls of ``program`` as ``atomicAdd`` in place for ``target``."""
    if isinstance(program, A.ShaderNode) and str(target or "").lower() not in _KEEPS:
        _Subtractions(program).run_program()


def add_negated_floats(program, target) -> None:
    """Write the ``atomicSub`` calls on floats of ``program`` as ``atomicAdd`` in place for ``target``."""
    target = str(target or "").lower()
    if isinstance(program, A.ShaderNode) and target not in _KEEPS_FLOATS:
        _FloatSubtractions(program, singles=target not in _KEEPS_SINGLES).run_program()
