"""Integer constants that wrap (``3u - 100u``, ``1 << 31``), written as their value where the target's compiler refuses the sum.

C and the shading languages define unsigned arithmetic modulo a power of two. rustc and the WGSL compilers evaluate
an expression of literals while they compile and reject one that leaves its type.
"""

from __future__ import annotations

from .. import ast as A
from .annotate import int32_literal
from .hub_types import HubType
from .rewrite import child_slot_list, get_child, set_child
from .scoped_walk import ScopedWalker

__all__ = ["fold_wrapped_constants"]

_TARGETS = frozenset({"rust", "rs", "wgsl"})
_NAMES = {32: "uint", 64: "uint64_t"}
_ARITHMETIC = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
}


class _Folder(ScopedWalker):
    changed = 0

    def literal(self, node):
        """``(value, type)`` of an integer literal, else ``None``."""
        if not isinstance(node, A.LiteralNode):
            return None
        kind = self.scope.infer(node)
        if not isinstance(kind, HubType) or kind.lanes != 1 or kind.kind not in "iu":
            return None
        value = node.value
        if isinstance(value, bool) or not isinstance(value, (int, str)):
            return None
        try:
            return int(str(value).rstrip("uUlL"), 0), kind
        except ValueError:
            return None

    def folded(self, node):
        """``(value, type)`` of an operation on literals before it wraps, else ``None``."""
        if isinstance(node, A.UnaryOpNode) and node.operator in {"-", "~"}:
            operand = self.literal(node.operand)
            if operand is None or operand[1].kind != "u":
                return None
            value = -operand[0] if node.operator == "-" else ~operand[0]
            return value, operand[1]
        if not isinstance(node, A.BinaryOpNode):
            return None
        if node.operator == "<<":
            shifted, amount = self.literal(node.left), self.literal(node.right)
            if shifted is None or amount is None or amount[0] >= shifted[1].bits:
                return None
            return shifted[0] << amount[0], shifted[1]
        if node.operator not in _ARITHMETIC:
            return None
        left, right = self.literal(node.left), self.literal(node.right)
        if left is None or right is None:
            return None
        unsigned = [k.bits for _, k in (left, right) if k.kind == "u"]
        bits = max(left[1].bits, right[1].bits)
        if not unsigned or max(unsigned) < bits:
            return None
        return _ARITHMETIC[node.operator](left[0], right[0]), HubType("u", bits)

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            found = self.folded(child)
            if found is None:
                continue
            value, kind = found
            wrapped = value % (1 << kind.bits)
            if kind.kind == "i" and kind.bits == 32:
                # C++20 and the shading languages shift the bits, sign included.
                if value < 1 << 31:
                    continue
                literal = int32_literal(
                    wrapped - (1 << 32) if wrapped >> 31 else wrapped
                )
            elif kind.kind == "u" and kind.bits in _NAMES and wrapped != value:
                literal = A.LiteralNode(wrapped, A.PrimitiveType(_NAMES[kind.bits]))
            else:
                continue
            set_child(node, field, key, literal)
            self.changed += 1

    visit_declaration = visit


def fold_wrapped_constants(program, target) -> int:
    if str(target).lower() not in _TARGETS:
        return 0
    folder = _Folder(program)
    folder.run_program()
    return folder.changed
