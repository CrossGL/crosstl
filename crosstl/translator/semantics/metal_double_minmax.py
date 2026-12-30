"""Select a CUDA or HIP binary64 operand without converting either to float."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .hub_types import call_name

EXTREMA = frozenset({"fmin", "fmax"})


def _definition(name, op):
    # PTX min.f64 and max.f64 order negative zero below positive zero.
    # The same choice is valid for HIP's minNum and maxNum. A lone NaN
    # loses to any number. For two NaNs, quiet the second payload.
    comparison = "<" if op == "fmin" else ">"
    return deepcopy(parsed_function(f"""
uint64_t {name}(uint64_t a, uint64_t b) {{
    uint64_t sign_bit = uint64_t(1u) << 63u;
    uint64_t infinity_bits = uint64_t(0x7ff00000u) << 32u;
    uint64_t ax = a & ~sign_bit;
    uint64_t bx = b & ~sign_bit;
    if (ax > infinity_bits) {{
        if (bx > infinity_bits) return b | (uint64_t(1u) << 51u);
        return b;
    }}
    if (bx > infinity_bits) return a;
    uint64_t key_a = (a & sign_bit) != 0u ? ~a : a ^ sign_bit;
    uint64_t key_b = (b & sign_bit) != 0u ? ~b : b ^ sign_bit;
    return key_a {comparison} key_b ? a : b;
}}
"""))


def select_double_words(program, calls):
    """Keep both arguments in the original call so each is evaluated once."""
    if not calls:
        return
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    names = {}
    for node in calls.values():
        op = call_name(node)
        if op not in names:
            names[op] = _unique("cgl_binary64_" + op, taken)
        node.name = node.function = A.IdentifierNode(names[op])
    program.functions = [_definition(name, op) for op, name in names.items()] + list(
        program.functions or []
    )
