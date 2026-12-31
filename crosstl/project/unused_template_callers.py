"""Templates that nothing instantiated, and the functions that call them.

Only the templates that an entry point reaches become concrete functions, and the others leave the program. A helper of
a shared header may still call one of those, as PyTorch's ``offset_from_thread_index`` calls ``pos_from_thread_index``
in kernels that use neither. A call to a function that is gone reads as an undeclared name, so the unused caller leaves
the program too. A template that only a member of a structure calls has to stay until the member is a function.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from typing import Any

from crosstl.backend.Metal.name_patterns import any_name

__all__ = [
    "remove_unused_callers_of_dropped_templates",
    "templates_called_by_structures",
]

_IDENTIFIERS = re.compile(r"[A-Za-z_]\w*")


def remove_unused_callers_of_dropped_templates(
    preprocessor: Any, source: str, template_names: Collection[str]
) -> str:
    """``source`` without the unreachable functions that call a template of ``template_names`` it no longer has."""
    if not template_names:
        return source
    template_spans = preprocessor._find_template_declaration_spans(source)
    reachable = preprocessor._reachable_function_spans(source, template_spans)
    if not reachable:
        return source
    remaining = {
        template.name for template in preprocessor._find_template_functions(source)
    }
    kept = set(reachable)
    functions = preprocessor._find_non_template_function_definitions(
        source, template_spans
    )
    unused = [function for function in functions if function.span not in kept]
    # An explicit specialization stays, whether a call selects it or not, and it needs the functions it calls.
    specializations = preprocessor._find_explicit_template_function_specializations(
        source, include_namespaced=True
    )
    unused = _never_named(
        source,
        unused,
        [function.body_span for function in functions if function.span in kept]
        + [
            (source.index("{", entry["span"][0]), entry["span"][1])
            for entry in specializations.values()
        ],
    )
    gone = set(template_names) - remaining
    removed: list[tuple[int, int, str]] = []
    while unused and gone:
        called = re.compile(rf"\b(?:{any_name(sorted(gone))})\s*[(<]")
        callers = [
            function
            for function in unused
            if called.search(source, function.body_span[0], function.body_span[1])
        ]
        removed.extend((*function.span, "") for function in callers)
        unused = [function for function in unused if function not in callers]
        gone = {function.name for function in callers}
    if not removed:
        return source
    return preprocessor._apply_text_replacements(source, removed)


def _never_named(
    source: str, unused: list[Any], used: list[tuple[int, int]]
) -> list[Any]:
    """The functions of ``unused`` that no code of ``used`` names: ``reduce(data, amin_float)`` calls ``amin_float`` too."""
    while used:
        named = {
            name
            for start, end in used
            for name in _IDENTIFIERS.findall(source, start, end)
        }
        used = [function.body_span for function in unused if function.name in named]
        unused = [function for function in unused if function.name not in named]
    return unused


def templates_called_by_structures(
    preprocessor: Any, source: str, templates: Collection[Any]
) -> set[str]:
    """The names of ``templates`` that a member of a structure names, such as ``init = zero<T>(0)``.

    No function of the program calls them while the structure is a template, or while only a template calls the member,
    as ``near<Pad>`` calls ``Pad::source(x)``. They look unused until then, as do the templates that they call.
    """
    bodies: dict[str, list[tuple[int, int]]] = {}
    for template in templates:
        bodies.setdefault(template.name, []).append(
            (template.body_start, template.span[1])
        )
    called = {
        name
        for structure in (
            *preprocessor._find_template_structs(source),
            *preprocessor._find_concrete_struct_definitions(source),
        )
        for name in _IDENTIFIERS.findall(source, *structure.span)
        if name in bodies
    }
    pending = list(called)
    while pending:
        for start, end in bodies[pending.pop()]:
            for name in _IDENTIFIERS.findall(source, start, end):
                if name in bodies and name not in called:
                    called.add(name)
                    pending.append(name)
    return called
