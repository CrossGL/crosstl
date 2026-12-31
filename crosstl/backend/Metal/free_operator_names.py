"""The overloadable operators that Metal import turns into named helpers, and the names it gives them."""

from __future__ import annotations

__all__ = [
    "ASSIGNMENT_OPERATORS",
    "COMPOUND_OPERATORS",
    "OPERATOR_HELPER_PREFIX",
    "OPERATOR_LABELS",
    "OPERATOR_TOKEN",
    "STEP_OPERATORS",
    "UNARY_OPERATORS",
    "operator_label",
    "updates_its_operand",
]

OPERATOR_HELPER_PREFIX = "crosstl_metal_operator_"
OPERATOR_LABELS = {
    "+": "add",
    "-": "subtract",
    "*": "multiply",
    "/": "divide",
    "%": "modulo",
    "&": "bit_and",
    "|": "bit_or",
    "^": "bit_xor",
    "<<": "shift_left",
    ">>": "shift_right",
    "==": "equal",
    "!=": "not_equal",
    "<": "less",
    ">": "greater",
    "<=": "less_equal",
    ">=": "greater_equal",
    "!": "not",
    "~": "complement",
    "+=": "add_assign",
    "-=": "subtract_assign",
    "*=": "multiply_assign",
    "/=": "divide_assign",
    "%=": "modulo_assign",
    "&=": "bit_and_assign",
    "|=": "bit_or_assign",
    "^=": "bit_xor_assign",
    "<<=": "shift_left_assign",
    ">>=": "shift_right_assign",
    "=": "assign",
}
COMPOUND_OPERATORS = frozenset(
    operator for operator, label in OPERATOR_LABELS.items() if label.endswith("_assign")
)
# The step behind its operand, `a++`, has an `int` as its second parameter ([over.inc]/1).
STEP_OPERATORS = {"++": "increment", "--": "decrement"}
# The operators that change their left operand: ``=`` too, which only a member can define.
ASSIGNMENT_OPERATORS = COMPOUND_OPERATORS | {"="}
# The operators that may take one operand, or none beside the object they are a member of.
UNARY_OPERATORS = frozenset({"+", "-", "!", "~", "*", *STEP_OPERATORS})
# A pattern for the operator after the word ``operator``.
OPERATOR_TOKEN = (
    r"(?:\+\+|--|<<=|>>=|<<|>>|[=!<>+\-*/%&|^]=|=|[+\-*/%<>&|^!~](?![&|+\-]))"
)


def operator_label(operator: str, arity: int) -> str | None:
    """The word for ``operator`` with ``arity`` operands in a helper's name; ``None`` when it has none."""
    if arity == 1 and operator in ("-", "*"):
        return {"-": "negate", "*": "dereference"}[operator]
    if operator in STEP_OPERATORS:
        label = STEP_OPERATORS[operator]
        return label if arity == 1 else f"post_{label}"
    return OPERATOR_LABELS.get(operator)


def updates_its_operand(operator: str, arity: int) -> bool:
    """Whether ``operator`` gives back its first operand after changing it, as ``a += b`` and ``++a`` do."""
    return operator in ASSIGNMENT_OPERATORS or operator in STEP_OPERATORS and arity == 1
