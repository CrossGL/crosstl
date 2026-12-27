"""``atomicSub(memory, value)`` for the targets that only add.

WGSL, CUDA and HIP have an atomic subtraction, and Rust's and Mojo's atomics too. GLSL, SPIR-V output, HLSL, Slang,
Metal output and OpenCL C output add the negated value. Integer addition wraps around in all of them, so the stored and
the returned values are the same, also for unsigned integers.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["lower_atomic_subtraction"]

_SUBTRACT = "atomicSub"
_KEEPS = frozenset({"wgsl", "webgpu", "cuda", "hip", "rust", "mojo", "cgl", "crossgl"})
_NEGATIVE = {
    ("i", 32): "int",
    ("u", 32): "uint",
    ("i", 64): "int64_t",
    ("u", 64): "uint64_t",
}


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
