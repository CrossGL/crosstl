"""Integer promotion of 8- and 16-bit integer scalars in Slang output.

CrossGL, MSL, CUDA, HIP and OpenCL C convert an 8- or 16-bit integer scalar operand to ``int`` before an
arithmetic, shift, bitwise or relational operator applies (C17 6.3.1.1, C++ [conv.prom]), so ``int8_t v = 12``
gives ``v * v == 144``. Slang computes those operators at the operands' width (``int8_t * int8_t`` is an
``int8_t``, OpIMul on 8-bit integers in SPIR-V), so the same expression wraps to -112. When the translation's source
promotes (``semantics/narrow.py`` PROMOTING_SOURCES, recorded by rule carrying), the Slang emitter therefore:

- writes a narrow scalar operand of such an operator as ``int(operand)`` and types the result as ``int`` (or the
  wider operand's type), as C does. Vector operations do not promote in any source (MSL section 2.2, OpenCL C
  6.3) and are left alone, as is an operator whose other operand has a type the emitter does not know;
- converts a promoted result stored into a narrow scalar (initializer, assignment, return value, argument) with an
  explicit ``T(e)``, which is the C conversion of the store (C++ [conv.integral]) and spares slangc's implicit
  conversion warning;
- writes ``a /= b``, ``a %= b``, ``a <<= b`` and ``a >>= b`` on a narrow scalar ``a`` as ``a = T(int(a) op b)``:
  Slang would convert ``b`` to ``a``'s type and divide or shift at 8 or 16 bits, which differs from the promoted
  result even after the store reduces it. The other compound assignments are exact modulo 2^N and stay as they are.
  A target of one of those four that cannot be evaluated twice is refused.
"""

from __future__ import annotations

from ..ast import AssignmentNode, BinaryOpNode, TernaryOpNode, UnaryOpNode
from ..semantics.hub_types import arithmetic_result, type_from_name
from ..semantics.narrow import PROMOTING_SOURCES
from ..semantics.rewrite import clone, is_pure

__all__ = ["SlangIntegerPromotionMixin", "source_promotes_narrow_scalars"]

SLANG_NARROW_SCALARS = frozenset({"int8_t", "uint8_t", "int16_t", "uint16_t"})
_RELATIONAL = frozenset({"<", "<=", ">", ">=", "==", "!="})
# Binary operators whose narrow scalar operands C promotes (C17 sections 6.5.5 to 6.5.12).
PROMOTING_BINARY = frozenset(
    {"+", "-", "*", "/", "%", "&", "|", "^", "<<", ">>"} | _RELATIONAL
)
PROMOTING_UNARY = frozenset({"-", "~", "+"})
# Marks an operand type the caller has not computed (``None`` means "unknown type").
_UNTYPED = object()
# Compound assignments whose narrow-width result is not the promoted result reduced modulo 2^N.
# slangc has no operator for these on a ``bool`` variable.
_BOOL_COMPOUND = frozenset({"+=", "-=", "*=", "/=", "%=", "<<=", ">>="})
_FLOATING = frozenset({"half", "float", "double"})
_SCALAR_NAMES = {
    "i32": "int",
    "u32": "uint",
    "i64": "int64_t",
    "u64": "uint64_t",
    "f16": "half",
    "f32": "float",
    "f64": "double",
}
# slangc converts the value of these to ``bool`` first, C the variable to ``int``.
_BOOL_BIT_COMPOUND = frozenset({"&=", "^="})
_REWRITTEN_COMPOUND = frozenset({"/=", "%=", "<<=", ">>="})


def source_promotes_narrow_scalars(program) -> bool:
    """Whether the source of ``program`` promotes narrow scalar operands, from its rule-carrying annotation."""
    rules = (getattr(program, "annotations", None) or {}).get("rule_carrying") or {}
    return rules.get("source") in PROMOTING_SOURCES


class SlangIntegerPromotionMixin:
    """C integer promotion of narrow scalar operands for Slang output of promoting sources."""

    slang_narrow_scalars_promote = False

    def slang_narrow_scalar_type(self, type_name):
        """The Slang spelling of ``type_name`` when it is an 8- or 16-bit integer scalar, else ``None``."""
        name = self.type_name_string(type_name) if type_name is not None else None
        if not name:
            return None
        try:
            mapped = self.convert_type(name)
        except (TypeError, ValueError):
            return None
        return mapped if mapped in SLANG_NARROW_SCALARS else None

    def slang_narrow_swizzle_type(self, type_name, width):
        """The type of ``width`` components of ``type_name`` when it is a ``vector<uint8_t, 3>``, else ``None``."""
        mapped = str(self.convert_type(type_name))
        component = mapped[len("vector<") :].partition(",")[0]
        if not mapped.startswith("vector<") or component not in SLANG_NARROW_SCALARS:
            return None
        return component if width == 1 else f"vector<{component}, {width}>"

    def _slang_known_scalar(self, type_name):
        if self.slang_narrow_scalar_type(type_name) is not None:
            return True
        if not type_name:
            return False
        value_type = type_from_name(type_name)
        return self.is_scalar_value_type(type_name) or (
            value_type is not None and value_type.lanes == 1
        )

    def slang_promoted_operands(self, node, left_type=_UNTYPED, right_type=_UNTYPED):
        """``(left, right)`` flags of the operands of ``node`` written as ``int(...)``, or ``None``.

        A caller that already typed the operands passes ``left_type`` and ``right_type``; typing them again here
        would double the work at every level of a binary chain.
        """
        if not self.slang_narrow_scalars_promote or node.op not in PROMOTING_BINARY:
            return None
        if left_type is _UNTYPED:
            left_type = self.expression_result_type(node.left)
        if right_type is _UNTYPED:
            right_type = self.expression_result_type(node.right)
        flags = (
            self.slang_narrow_scalar_type(left_type) is not None,
            self.slang_narrow_scalar_type(right_type) is not None,
        )
        if node.op in _RELATIONAL and (left_type == "bool") != (right_type == "bool"):
            # Slang converts the other operand of ``b == 5`` to bool, C the bool to int.
            flags = (flags[0] or left_type == "bool", flags[1] or right_type == "bool")
        if not any(flags):
            return None
        if not (
            self._slang_known_scalar(left_type) and self._slang_known_scalar(right_type)
        ):
            return None
        return flags

    def slang_promotes_unary(self, node, operand_type=_UNTYPED):
        if not (
            self.slang_narrow_scalars_promote
            and node.op in PROMOTING_UNARY
            and not getattr(node, "is_postfix", False)
        ):
            return False
        if operand_type is _UNTYPED:
            operand_type = self.expression_result_type(node.operand)
        # Slang's ``~b`` of a bool is ``!b``. C's is ``~int(b)``, which is never zero.
        return (
            self.slang_narrow_scalar_type(operand_type) is not None
            or operand_type == "bool"
        )

    def slang_promoted_operand_types(self, expr, left_type, right_type):
        """The operand types C computes ``expr`` in: a promoted narrow scalar is ``int``."""
        flags = self.slang_promoted_operands(expr, left_type, right_type)
        if flags is None:
            return left_type, right_type
        return ("int" if flags[0] else left_type), ("int" if flags[1] else right_type)

    def slang_promotes_arms(self, node):
        """Whether both arms of ``c ? a : b`` are written as ``int(...)``.

        C converts arms of two types as it does the operands of ``a + b``. Slang takes one of the narrow types.
        """
        if not self.slang_narrow_scalars_promote:
            return False
        arms = [
            self.slang_narrow_scalar_type(arm_type)
            or ("bool" if arm_type == "bool" else None)
            for arm_type in map(
                self.expression_result_type, (node.true_expr, node.false_expr)
            )
        ]
        return None not in arms and arms[0] != arms[1]

    def slang_arms_beside_bool(self, node, true_expr, false_expr):
        """The arms of ``c ? flag : 1.5``, where Slang would make a bool of the floating-point number."""
        types = [
            self.convert_type(self.type_name_string(arm_type)) if arm_type else None
            for arm_type in map(
                self.expression_result_type, (node.true_expr, node.false_expr)
            )
        ]
        texts = [true_expr, false_expr]
        for i, other in enumerate(types[::-1]):
            # A refused call is written as 0.
            if types[i] == "bool" and other in _FLOATING and texts[i] != "0":
                texts[i] = f"{other}({texts[i]})"
        return tuple(texts)

    @staticmethod
    def slang_chosen_scalar_type(true_type, false_type):
        """The type of ``c ? a : b`` with numbers of two types, or ``None`` for other values."""
        common = arithmetic_result(
            type_from_name(true_type), type_from_name(false_type)
        )
        if common is None or common.lanes != 1:
            return None
        return _SCALAR_NAMES.get(f"{common.kind}{common.bits}")

    def slang_promoted_store(self, expr, value, expected_type):
        """``value`` converted to the narrow scalar ``expected_type`` when it is a promoted ``int`` result."""
        if not self.slang_narrow_scalars_promote:
            return value
        narrow = self.slang_narrow_scalar_type(expected_type)
        if narrow is None:
            return value
        if isinstance(expr, BinaryOpNode):
            if expr.op not in PROMOTING_BINARY or expr.op in _RELATIONAL:
                return value
        elif isinstance(expr, TernaryOpNode):
            if not self.slang_promotes_arms(expr):
                return value
        elif not (
            isinstance(expr, UnaryOpNode)
            and expr.op in PROMOTING_UNARY
            and not getattr(expr, "is_postfix", False)
        ):
            return value
        result = self.expression_result_type(expr)
        if result is None or self.convert_type(self.type_name_string(result)) not in {
            "int",
            "uint",
        }:
            return value
        return f"{narrow}({value})"

    def slang_promoted_compound_assignment(self, node):
        """``a op= b`` as ``a = a op b`` where Slang computes another value for a narrow scalar, or none for a bool."""
        if not isinstance(node, AssignmentNode):
            return node
        stored = self.expression_result_type(node.left)
        if stored != "bool" or not (
            node.operator in _BOOL_COMPOUND
            or node.operator in _BOOL_BIT_COMPOUND
            and self.expression_result_type(node.right) != "bool"
        ):
            if (
                not self.slang_narrow_scalars_promote
                or node.operator not in _REWRITTEN_COMPOUND
                or self.slang_narrow_scalar_type(stored) is None
            ):
                return node
        if not is_pure(node.left):
            self.refuse_lowering(
                f"Slang compound assignment {node.operator} on a bool or an 8- or 16-bit integer: its target must be "
                "evaluated twice to compute the promoted result, and it has side effects"
            )
            return node
        operation = BinaryOpNode(clone(node.left), node.operator[:-1], node.right)
        operation.source_location = getattr(node, "source_location", None)
        rewritten = AssignmentNode(node.left, operation, "=")
        rewritten.source_location = getattr(node, "source_location", None)
        return rewritten
