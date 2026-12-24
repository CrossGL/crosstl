"""Calls to constrained free-function templates, including the calls nested in other calls' arguments.

``_find_static_constexpr_calls`` reports the outermost call of each name and resumes after its closing parenthesis,
so in::

    out[i] = min(4.0f, max(0.0f, x[i]));

it finds ``min`` but not ``max``. The constrained-call pass then never bound ``max``: the outer call stayed untyped,
because its second argument calls a source template, and the translation was refused. A call nested in an argument
is a call of its own ([expr.call]) that overload resolution binds before the enclosing call can use its type.
:func:`constrained_call_references` reports it too, so the pass binds it in one round and the enclosing call, which
waits for that binding (unreachable_constrained_callers.py), in the next.
"""

from __future__ import annotations

import dataclasses
from typing import Any

__all__ = ["constrained_call_references"]


def constrained_call_references(
    preprocessor: Any, code: str, names: set[str]
) -> list[Any]:
    """Every call to one of ``names`` in ``code``, nested calls included, in source order."""

    references = []
    pending = list(preprocessor._find_static_constexpr_calls(code, names))
    while pending:
        call = pending.pop()
        references.append(call)
        start = call.argument_open + 1
        for nested in preprocessor._find_static_constexpr_calls(
            code[start : call.span[1] - 1], names
        ):
            pending.append(
                dataclasses.replace(
                    nested,
                    span=(nested.span[0] + start, nested.span[1] + start),
                    argument_open=nested.argument_open + start,
                )
            )
    references.sort(key=lambda call: call.span)
    return references
