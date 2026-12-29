"""Exact binary64 comparisons on the 64-bit storage words Metal can represent."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .rewrite import call, child_slots, get_child, set_child

__all__ = ["COMPARISONS", "compare_double_words"]

# Reversing the arguments lets ordered comparisons share two definitions.
_OPERATORS = {"<": "lt", ">": "lt", "<=": "le", ">=": "le", "==": "eq", "!=": "eq"}
COMPARISONS = frozenset(_OPERATORS)


def _definition(name, kind):
    # Negative encodings run in the opposite direction. Complement them
    # and move positive encodings above them. NaNs are unordered and the
    # two zeros must compare equal before mapping the encodings to keys.
    start = f"""
bool {name}(uint64_t a, uint64_t b) {{
    uint64_t sign_bit = uint64_t(1u) << 63u;
    uint64_t infinity_bits = uint64_t(0x7ff00000u) << 32u;
    uint64_t ax = a & ~sign_bit;
    uint64_t bx = b & ~sign_bit;
    if (ax > infinity_bits || bx > infinity_bits) return false;
"""
    if kind == "eq":
        body = "return a == b || (ax | bx) == 0u;"
    else:
        comparison = "<" if kind == "lt" else "<="
        both_zero = "false" if kind == "lt" else "true"
        body = f"""
    if ((ax | bx) == 0u) return {both_zero};
    uint64_t key_a = (a & sign_bit) != 0u ? ~a : a ^ sign_bit;
    uint64_t key_b = (b & sign_bit) != 0u ? ~b : b ^ sign_bit;
    return key_a {comparison} key_b;
"""
    return deepcopy(parsed_function(start + body + "\n}"))


def compare_double_words(program, comparisons):
    """Pass each operand once to a helper and keep all ordinary comparisons as they were."""
    if not comparisons:
        return
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    names = {}
    for parent in program.walk():
        for field, key in child_slots(parent):
            node = get_child(parent, field, key)
            if comparisons.get(id(node)) is not node:
                continue
            operator = node.operator
            kind = _OPERATORS[operator]
            if kind not in names:
                names[kind] = _unique("cgl_binary64_" + kind, taken)
            operands = [node.left, node.right]
            if operator in {">", ">="}:
                operands.reverse()
            result = call(names[kind], operands)
            if operator == "!=":
                result = A.UnaryOpNode("!", result)
            set_child(parent, field, key, result)
    program.functions = [
        _definition(name, kind) for kind, name in names.items()
    ] + list(program.functions or [])
