"""Integer constants that wrap (``3u - 100u``, ``1 << 31``), written as their value where the target's compiler refuses the sum.

C and the shading languages define unsigned arithmetic modulo a power of two, and the shading languages wrap signed
arithmetic too (GLSL 4.60 section 4.1.3). rustc and the WGSL compilers evaluate an expression of literals and constants
while they compile and reject one that leaves its type.
"""

from __future__ import annotations

import operator

from .. import ast as A
from .annotate import int32_literal
from .constant_walk import ConstantWalker
from .hub_types import HubType, call_name, type_from_name, type_from_node
from .rewrite import child_slot_list, get_child, set_child

__all__ = ["fold_wrapped_constants", "narrowed_wide_literal"]

_TARGETS = frozenset({"rust", "rs", "wgsl"})
_NAMES = {32: "uint", 64: "uint64_t"}
_ARITHMETIC = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
}


_BITWISE = {
    "&": lambda a, b: a & b,
    "|": lambda a, b: a | b,
    "^": lambda a, b: a ^ b,
}


def _wrapped(value, kind):
    """``value`` as the bits of the integer type ``kind`` hold it."""
    value %= 1 << kind.bits
    if kind.kind == "i" and value >> (kind.bits - 1):
        value -= 1 << kind.bits
    return value


class _Folder(ConstantWalker):
    def constant_value(self, declared, value):
        return value if type_from_node(declared) == value[1] else None

    def value(self, node):
        """``(value, type)`` of an expression of integer literals and constants, else ``None``."""
        if isinstance(node, A.LiteralNode):
            return self.literal(node)
        if isinstance(node, A.IdentifierNode):
            return self.named(node)
        if isinstance(node, A.FunctionCallNode):
            if len(node.arguments or []) != 1:
                return None
            # A 64-bit size_t may be formed from a folded 32-bit byte count.
            kind = type_from_name(call_name(node))
            if (
                kind is None
                or kind.kind not in {"u", "i"}
                or kind.bits not in _NAMES
                or kind.lanes != 1
            ):
                return None
            operand = self.value(node.arguments[0])
            if operand is None or operand[1].bits not in _NAMES:
                return None
            return _wrapped(operand[0], kind), kind
        found = self.folded(node)
        return None if found is None else (_wrapped(*found), found[1])

    def literal(self, node):
        """``(value, type)`` of an integer literal, else ``None``."""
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
        """``(value, type)`` of an operation on constants before it wraps, else ``None``."""
        if isinstance(node, A.UnaryOpNode) and node.operator in {"-", "~"}:
            operand = self.value(node.operand)
            if operand is None:
                return None
            value = -operand[0] if node.operator == "-" else ~operand[0]
            return value, operand[1]
        if not isinstance(node, A.BinaryOpNode):
            return None
        left = self.value(node.left)
        right = self.value(node.right) if left is not None else None
        if right is None:
            return None
        if node.operator in {"<<", ">>"}:
            if not 0 <= right[0] < left[1].bits:
                return None
            shift = operator.lshift if node.operator == "<<" else operator.rshift
            return shift(left[0], right[0]), left[1]
        bits = max(left[1].bits, right[1].bits)
        unsigned = any(k.kind == "u" and k.bits == bits for _, k in (left, right))
        kind = HubType("u" if unsigned else "i", bits)
        if node.operator in _ARITHMETIC:
            return _ARITHMETIC[node.operator](left[0], right[0]), kind
        if node.operator in _BITWISE:
            left, right = _wrapped(left[0], kind), _wrapped(right[0], kind)
            return _BITWISE[node.operator](left, right), kind
        return None

    def visit(self, node):
        for field, key in child_slot_list(node):
            child = get_child(node, field, key)
            found = self.folded(child)
            if found is None:
                continue
            value, kind = found
            wrapped = _wrapped(value, kind)
            if wrapped == value:
                continue
            if kind.kind == "i" and kind.bits == 32:
                literal = int32_literal(wrapped)
            elif kind.kind == "u" and kind.bits in _NAMES:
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


def narrowed_wide_literal(call):
    """An explicit conversion of wide integer arithmetic on literals to a 32-bit result.

    glslang's HLSL reader rejects uint64_t(1), and reads 1UL as 32 bits.
    Only narrow after evaluating the complete expression at its original width.
    No program bindings are visible here, so a local cannot be mistaken for a constant.
    """
    if len(call.arguments or ()) != 1 or not isinstance(
        call.arguments[0], A.BinaryOpNode
    ):
        return None
    name = call_name(call)
    if name not in {"int", "i32", "uint", "u32"}:
        return None
    operand = _Folder(None).value(call.arguments[0])
    if operand is None or operand[1].bits != 64:
        return None
    kind = type_from_name(name)
    value = _wrapped(operand[0], kind)
    if kind.kind == "i":
        return int32_literal(value)
    return A.LiteralNode(value, A.PrimitiveType("uint"))
