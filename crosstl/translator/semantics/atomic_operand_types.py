"""Operands of 32-bit atomics that are 64 bits wide, converted to the type of the memory.

HLSL and Slang convert the operands of ``InterlockedAdd(memory, value)`` to the type of ``memory``, also from
``int64_t``, which the literal ``-2147483648`` is: the minus applies to 2147483648, which no ``int`` holds. GLSL,
HLSL's own typed buffers and MSL have no atomic with a wider operand than its memory, and WGSL has no wider integer.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .rewrite import call
from .scoped_walk import ScopedWalker

__all__ = ["convert_atomic_operands"]

_OPERATIONS = frozenset(
    {
        *("atomicAdd", "atomicSub", "atomicMin", "atomicMax", "atomicAnd", "atomicOr"),
        *("atomicXor", "atomicExchange", "atomicCompSwap", "atomicCompareExchange"),
    }
)
_INT_MIN = 2147483648


def convert_atomic_operands(program, target) -> None:
    if isinstance(program, A.ShaderNode) and target not in ("cgl", "crossgl"):
        _Operands(program).run_program()


def _is_int_min(node):
    return (
        isinstance(node, A.UnaryOpNode)
        and node.op == "-"
        and isinstance(node.operand, A.LiteralNode)
        and str(node.operand.value).rstrip("lL") == str(_INT_MIN)
    )


class _Operands(ScopedWalker):
    def visit(self, node):
        if not isinstance(node, A.FunctionCallNode):
            return
        name = call_name(node)
        if name not in _OPERATIONS or name in self.scope.functions:
            return
        arguments = node.arguments
        memory = self.scope.infer(arguments[0]) if arguments else None
        if memory is None or memory.kind not in "iu" or memory.bits != 32:
            return
        count = 3 if name.startswith("atomicComp") else 2
        for index in range(1, min(count, len(arguments))):
            value = self.scope.infer(arguments[index])
            if value is None or value.kind not in "iu" or value.bits != 64:
                continue
            if memory.kind == "i" and _is_int_min(arguments[index]):
                integer = A.PrimitiveType("int")
                arguments[index] = A.BinaryOpNode(
                    A.LiteralNode(1 - _INT_MIN, integer),
                    "-",
                    A.LiteralNode(1, integer),
                )
                continue
            kind = "int" if memory.kind == "i" else "uint"
            arguments[index] = call(kind, [arguments[index]])
