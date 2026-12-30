"""Store directly rounded operations on two binary64 words in Metal."""

from __future__ import annotations

from copy import deepcopy

from .. import ast as A
from .builtin_definitions import parsed_function
from .compute_entry_values import _unique
from .metal_double_division import QUOTIENT
from .metal_double_multiplication import PRODUCT
from .rewrite import call, clone

OPERATIONS = {"+": "add", "-": "add", "*": "mul", "/": "div"}


def _sum(name):
    # Keep three bits below the significand. Alignment shifts a nonzero
    # discarded tail into the low bit, even when the kept part is zero.
    # Cancellation can need many left shifts only at exponent gaps 0 and 1,
    # where alignment is exact. A wider gap needs at most one left shift.
    #
    # Add 3 plus the retained low bit before dropping three bits to round
    # halfway cases to even. Adding the hidden bit to a biased exponent
    # reduced by one packs subnormals and rounding carries without a branch.
    return deepcopy(parsed_function(f"""
uint64_t {name}(uint64_t a, uint64_t b, bool subtract) {{
    uint64_t sign_bit = uint64_t(1u) << 63u;
    uint64_t hidden = uint64_t(1u) << 52u;
    uint64_t infinity = uint64_t(0x7ff00000u) << 32u;
    uint64_t ax = a & ~sign_bit;
    uint64_t bx = b & ~sign_bit;
    if (ax > infinity) return a | (hidden >> 1u);
    if (bx > infinity) return b | (hidden >> 1u);
    uint64_t y = subtract ? b ^ sign_bit : b;
    uint64_t large = ax >= bx ? a : y;
    uint64_t small = ax >= bx ? y : a;
    uint64_t sign = large & sign_bit;
    bool opposite = sign != (small & sign_bit);
    uint64_t big_mag = large & ~sign_bit;
    uint64_t low_mag = small & ~sign_bit;
    if (big_mag == infinity) {{
        if (opposite && low_mag == infinity) return infinity | (hidden >> 1u);
        return large;
    }}
    if (opposite && ax == bx) return uint64_t(0u);
    if (low_mag == 0u) return large;

    uint exponent = uint(big_mag >> 52u);
    uint low_exp = uint(low_mag >> 52u);
    uint64_t fraction = hidden - 1u;
    uint64_t x_sig = big_mag & fraction;
    uint64_t y_sig = low_mag & fraction;
    if (exponent == 0u) exponent = 1u;
    else x_sig = x_sig | hidden;
    if (low_exp == 0u) low_exp = 1u;
    else y_sig = y_sig | hidden;
    uint gap = exponent - low_exp;
    if (gap >= 56u) return large;
    x_sig = x_sig << 3u;
    y_sig = y_sig << 3u;
    uint64_t discarded = (uint64_t(1u) << gap) - 1u;
    uint64_t sticky = (y_sig & discarded) != 0u ? uint64_t(1u) : uint64_t(0u);
    y_sig = (y_sig >> gap) | sticky;
    uint64_t amount = opposite ? x_sig - y_sig : x_sig + y_sig;
    if (amount >= (hidden << 4u)) {{
        amount = (amount >> 1u) | (amount & 1u);
        exponent = exponent + 1u;
        if (exponent == 2047u) return sign | infinity;
    }} else if (amount < (hidden << 3u) && exponent > 1u) {{
        uint high = uint(amount >> 32u);
        uint power = high == 0u ? uint(findMSB(uint(amount))) : 32u + uint(findMSB(high));
        uint shift = 55u - power;
        if (shift >= exponent) shift = exponent - 1u;
        amount = amount << shift;
        exponent = exponent - shift;
    }}
    uint64_t rounded = (amount + 3u + ((amount >> 3u) & 1u)) >> 3u;
    uint64_t magnitude = (uint64_t(exponent - 1u) << 52u) + rounded;
    return sign | magnitude;
}}
"""))


def combine_double_words(program, stores, saved_indices):
    """Keep both operands in the original store, passing each once."""
    if not stores:
        return
    taken = {
        node.name
        for node in program.walk()
        if isinstance(getattr(node, "name", None), str)
    }
    # A compound assignment evaluates its destination index just once.
    # Insert the private copy at the store, inside its original branch or loop.
    for block, saves in saved_indices:
        statements = []
        for statement in block.statements:
            if id(statement) in saves:
                store, index_type = saves[id(statement)]
                name = _unique("cgl_binary64_index", taken)
                target = store.target
                statements.append(A.VariableNode(name, index_type, target.index_expr))
                target.index_expr = target.index = A.IdentifierNode(name)
                store.value = A.BinaryOpNode(
                    clone(target), store.operator[0], store.value
                )
                store.operator = "="
            statements.append(statement)
        block.statements = statements
    helpers = {}
    definitions = []
    for store in stores.values():
        expr = store.value
        operation = OPERATIONS[expr.operator]
        if operation not in helpers:
            name = _unique("cgl_binary64_" + operation, taken)
            helpers[operation] = name
            if operation == "add":
                definitions.append(_sum(name))
            else:
                body = {"mul": PRODUCT, "div": QUOTIENT}[operation]
                definitions.append(
                    deepcopy(parsed_function(body.replace("NAME", name)))
                )
        arguments = [expr.left, expr.right]
        if operation == "add":
            arguments.append(
                A.LiteralNode(expr.operator == "-", A.PrimitiveType("bool"))
            )
        store.value = store.right = call(helpers[operation], arguments)
    program.functions = definitions + list(program.functions or [])
