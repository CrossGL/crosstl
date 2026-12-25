"""``for`` loop updates that HLSL writes as statements rather than one expression.

A buffer store of a matrix or a structure takes a temporary and several ``Store`` calls, which a loop header cannot
hold. HLSL output joined them there without separators, which DXC rejects. The updates now run at the start of every
iteration but the first, before the condition, so that a ``continue`` in the body still reaches them.
"""

from __future__ import annotations

__all__ = ["hlsl_statement_loop_update"]

_PAD = "    "


def hlsl_statement_loop_update(gen, updates, condition, condition_guard, indent):
    """The declaration before the loop and the statements that open its body, in place of its condition and update."""
    updates = updates if isinstance(updates, list) else [updates]
    repeated = gen.next_hlsl_temp_variable("loop_repeated")
    outer, body, inner = (_PAD * (indent + level) for level in range(3))
    declaration = f"{outer}bool {repeated} = false;\n"
    code = f"{body}if ({repeated}) {{\n"
    for update in updates:
        for line in gen.generate_hlsl_discarded_update(update).split("\n"):
            code += f"{inner}{line.rstrip(';')};\n"
    code += f"{body}}}\n{body}{repeated} = true;\n"
    if condition:
        code += f"{body}if (!({condition})) {{\n{inner}break;\n{body}}}\n"
    return declaration, code + condition_guard
