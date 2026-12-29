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

import bisect
import dataclasses
import re
from typing import Any

from .preprocessing.support import (
    DEFAULT_EXPLICIT_TEMPLATE_SPECIALIZATION_LIMIT,
    SPECIALIZATIONS_PER_EXPLICIT_INSTANTIATION,
)

__all__ = [
    "allow_written_specializations",
    "constrained_call_references",
    "spans_without_calls",
]


def constrained_call_references(
    preprocessor: Any,
    code: str,
    names: set[str],
    start: int = 0,
    nested_names: set[str] | None = None,
) -> list[Any]:
    """Every call to one of ``names`` in ``code`` from ``start`` on, nested calls included, in source order.

    ``nested_names`` limits the calls that are reported from the arguments of another one.
    """

    references = []
    pending = list(preprocessor._find_static_constexpr_calls(code, names, start))
    while pending:
        call = pending.pop()
        references.append(call)
        inner = call.argument_open + 1
        for nested in preprocessor._find_static_constexpr_calls(
            code[inner : call.span[1] - 1],
            names if nested_names is None else nested_names,
        ):
            pending.append(
                dataclasses.replace(
                    nested,
                    span=(nested.span[0] + inner, nested.span[1] + inner),
                    argument_open=nested.argument_open + inner,
                )
            )
    references.sort(key=lambda call: call.span)
    return references


def allow_written_specializations(
    preprocessor: Any, code: str, template_ids: list[tuple[int, int]]
) -> None:
    """Raise the default specialization limit by the called ``template_ids`` that the source itself writes out.

    A kernel that switches over ``reduce<T, OP, 2048>(...)`` to ``reduce<T, OP, 1>(...)`` enumerates its instantiations
    like a list of explicit ones does. The limit guards against templates that instantiate each other without end, so
    calls in instantiated functions raise nothing. A limit that the user configured stays.
    """
    if preprocessor.specialization_limit_is_configured:
        return
    instantiated = [
        function.body_span
        for function in preprocessor._find_non_template_function_definitions(
            code, preprocessor._find_template_declaration_spans(code)
        )
        if function.name in preprocessor._materialized_function_names
    ]
    written = {
        re.sub(r"\s+", "", code[start:end])
        for start, end in template_ids
        if preprocessor._containing_span(start, instantiated) is None
    }
    count = sum("<" in template_id for template_id in written)
    preprocessor.max_template_specializations = max(
        preprocessor.max_template_specializations,
        DEFAULT_EXPLICIT_TEMPLATE_SPECIALIZATION_LIMIT
        + SPECIALIZATIONS_PER_EXPLICIT_INSTANTIATION * count,
    )


def spans_without_calls(
    calls: list[Any],
    body_spans: list[tuple[int, int]],
    template_spans: list[tuple[int, int]],
    structs: list[Any],
) -> list[tuple[int, int]]:
    """``template_spans`` and those of ``body_spans`` that hold none of ``calls``, which need no types of locals.

    A call reads the variables of its own function, of its class and of the file. Libraries share headers with
    hundreds of helpers of which a program's kernels call a few constrained ones.
    """
    positions = sorted(call.span[0] for call in calls)
    owners = []  # The outermost structures.
    for span in sorted(struct.span for struct in structs):
        if not owners or owners[-1][1] <= span[0]:
            owners.append(span)
    unread = []
    for start, end in body_spans:
        owner = bisect.bisect_right(owners, (start, end)) - 1
        if bisect.bisect_left(positions, start) == bisect.bisect_left(
            positions, end
        ) and (owner < 0 or owners[owner][1] <= start):
            unread.append((start, end))
    return sorted(template_spans + unread)
