"""Operators that a Rust program defines for its own types, called as the functions of their ``impl`` blocks.

``a * b`` calls ``<A as Mul<B>>::mul(a, b)`` when the program implements :mod:`core::ops` for one of the operand types
(The Rust Reference, "Arithmetic and Logical Binary Operators"), ``a += b`` calls ``add_assign``, ``-a`` calls
``neg``, and ``a == b`` calls ``PartialEq::eq``. CrossGL has no operator overloads, so the importer writes the call.
Which function an operator names follows from the types of both operands, as in Rust: ``f32 * Complex`` and
``Complex * f32`` are separate implementations. Built-in types keep the CrossGL operator.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .generic_instances import generic_parameter_names
from .value_types import _is_unsuffixed_numeric_literal

_BINARY_TRAITS = {
    "Add": ("+", "add"),
    "Sub": ("-", "sub"),
    "Mul": ("*", "mul"),
    "Div": ("/", "div"),
    "Rem": ("%", "rem"),
    "BitAnd": ("&", "bitand"),
    "BitOr": ("|", "bitor"),
    "BitXor": ("^", "bitxor"),
    "Shl": ("<<", "shl"),
    "Shr": (">>", "shr"),
}
_OPERATOR_TRAITS = {
    **_BINARY_TRAITS,
    **{
        f"{name}Assign": (f"{operator}=", f"{method}_assign")
        for name, (operator, method) in _BINARY_TRAITS.items()
    },
    "PartialEq": ("==", "eq"),
}
_NUMERIC_TYPES = frozenset(
    "f16 f32 f64 i8 i16 i32 i64 isize u8 u16 u32 u64 usize".split()
)
_UNARY_TRAITS = {"Neg": ("-", "neg"), "Not": ("!", "not")}


@dataclass(frozen=True)
class OperatorImpl:
    """One implementation of an operator trait."""

    operator: str
    method: str
    # The implementing type, and the right operand's type (``None`` for a unary operator).
    left: str
    right: str | None
    result: str | None
    generics: tuple[str, ...] = field(default=())


def _bare_type(type_name):
    """``type_name`` without the reference in front of it."""
    text = str(type_name or "").strip()
    while text.startswith("&"):
        text = text[1:].strip()
        if text.startswith("'"):
            text = text.partition(" ")[2].strip()
        text = text.removeprefix("mut ").strip()
    return text


class RustOperatorImplMixin:
    """Operator trait members of ``RustToCrossGLConverter``."""

    def collect_operator_impls(self, ast):
        """Read the operator traits the program implements, and drop implementations that repeat one for references.

        ``impl Mul for V`` and ``impl Mul<&V> for &V`` are the same function here, because a reference is imported as
        the value it refers to. The implementation with the fewest references is kept.
        """
        self.operator_impls = []
        self.unary_operator_impls = []
        kept = {}
        for block in getattr(ast, "impl_blocks", None) or []:
            found = self._operator_impl(block)
            if found is None:
                continue
            implementation, references = found
            key = (implementation.method, implementation.left, implementation.right)
            other = kept.get(key)
            if other is None or references < other[1]:
                kept[key] = (block, references, implementation)
        self.repeated_operator_blocks = set()
        chosen = {id(block) for block, _references, _implementation in kept.values()}
        for block in getattr(ast, "impl_blocks", None) or []:
            if self._operator_impl(block) is not None and id(block) not in chosen:
                self.repeated_operator_blocks.add(id(block))
        for _block, _references, implementation in kept.values():
            (
                self.unary_operator_impls
                if implementation.right is None
                else self.operator_impls
            ).append(implementation)

    @staticmethod
    def impl_type_aliases(block):
        """``Self::Name`` to type for the associated types of an ``impl`` block."""
        return {
            f"Self::{alias.name}": _bare_type(alias.alias_type)
            for alias in getattr(block, "type_aliases", None) or []
            if getattr(alias, "name", None) and getattr(alias, "alias_type", None)
        }

    def _operator_impl(self, block):
        """``(implementation, number of reference types)`` of an ``impl`` block, or ``None`` for another trait."""
        if getattr(block, "is_negative", False):
            return None
        trait = str(getattr(block, "trait_name", None) or "")
        name, _, arguments = trait.partition("<")
        name = name.strip().rsplit("::", 1)[-1]
        unary = name in _UNARY_TRAITS
        if not unary and name not in _OPERATOR_TRAITS:
            return None
        operator, method = (_UNARY_TRAITS if unary else _OPERATOR_TRAITS)[name]
        function = next((f for f in block.functions if f.name == method), None)
        if function is None:
            return None
        owner = _bare_type(block.struct_name)
        argument = arguments.rstrip()[:-1].strip() if arguments else ""
        right = _bare_type(argument) if argument else owner
        result = _bare_type(function.return_type)
        aliases = self.impl_type_aliases(block)
        if result in aliases:
            result = aliases[result]
        implementation = OperatorImpl(
            operator=operator,
            method=method,
            left=owner,
            right=None if unary else owner if right == "Self" else right,
            result=owner if result == "Self" else result,
            generics=tuple(generic_parameter_names(block.generics)),
        )
        references = str(block.struct_name).startswith("&") + argument.startswith("&")
        return implementation, references

    def _operand_match(self, pattern, node, generics):
        """``(known, substitutions)``: whether the type of ``node`` is known, and how it matches ``pattern``.

        An unsuffixed literal has the numeric type that the operator's implementations leave for it.
        """
        if _is_unsuffixed_numeric_literal(node):
            return False, {} if pattern in _NUMERIC_TYPES else None
        operand = self.infer_value_type(node)
        if operand is None:
            return False, {}
        return True, self._type_match(pattern, _bare_type(operand), generics)

    def _type_match(self, pattern, operand, generics):
        """The generic substitutions that make ``pattern`` the type ``operand``, or ``None``."""
        matched = self.match_impl_receiver_type(pattern, operand, generics)
        if matched is None and self.map_type(pattern) == self.map_type(operand):
            return {}
        return matched

    def find_operator_impl(self, operator, left_node, right_node):
        """``(implementation, generic substitutions)`` of ``left operator right``, or ``None`` for the CrossGL one."""
        possible = []
        for implementation in self.operator_impls:
            if implementation.operator != operator:
                continue
            generics = implementation.generics
            left_known, left = self._operand_match(
                implementation.left, left_node, generics
            )
            right_known, right = self._operand_match(
                implementation.right, right_node, generics
            )
            if left is None or right is None or not (left_known or right_known):
                continue
            found = implementation, {**left, **right}
            if left_known and right_known:
                return found
            possible.append(found)
        return possible[0] if len(possible) == 1 else None

    def _operator_call(self, implementation, operands):
        prefix = self.impl_function_prefix(implementation.left)
        return f"{prefix}_{implementation.method}({', '.join(operands)})"

    def format_operator_impl(self, operator, left_node, right_node, left, right):
        """The call that ``left operator right`` is for the program's own types, or ``None``."""
        negated = operator == "!="
        found = self.find_operator_impl(
            "==" if negated else operator, left_node, right_node
        )
        if found is None:
            return None
        call = self._operator_call(found[0], [left, right])
        return f"(!{call})" if negated else call

    def infer_operator_impl_type(self, expression):
        found = self.find_operator_impl(
            expression.op, expression.left, expression.right
        )
        return None if found is None else self._operator_result(*found)

    def find_unary_operator_impl(self, expression):
        operand = None
        for implementation in self.unary_operator_impls:
            if implementation.operator != getattr(expression, "op", None):
                continue
            operand = operand or self.infer_value_type(expression.operand)
            if operand is None:
                return None
            matched = self._type_match(
                implementation.left, _bare_type(operand), implementation.generics
            )
            if matched is not None:
                return implementation, matched
        return None

    def format_unary_operator_impl(self, expression, operand):
        found = self.find_unary_operator_impl(expression)
        return None if found is None else self._operator_call(found[0], [operand])

    def infer_unary_operator_impl_type(self, expression):
        found = self.find_unary_operator_impl(expression)
        return None if found is None else self._operator_result(*found)

    def _operator_result(self, implementation, substitutions):
        if substitutions and implementation.result:
            return self.apply_type_substitutions(implementation.result, substitutions)
        return implementation.result
