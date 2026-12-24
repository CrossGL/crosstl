"""Calls of static member functions that were lowered before the calling function was instantiated.

::

    template <> struct Atomic<float> { static void add(device atomic<float>* d, long i, float v) { ... } };

    template <Mode M, typename T, typename I>
    void accumulate(device const T* v, device const I* i, device Atomic_t<T>* d) { Atomic<T>::add(d, i[0], v[0]); }

Member lowering writes ``Atomic_float::add`` as the free function ``Atomic_float__add`` and leaves a structure without
members. ``accumulate<Mode::sum>(v, i, d)``, whose other template arguments are deduced, is instantiated after that, and its
``Atomic_float::add(d, i[0], v[0])`` names the member. ``name_lowered_static_calls`` writes the name of the function the
member became. A member with overloads became several functions; such a call stays as written and is refused.
"""

from __future__ import annotations

import re
from typing import Any

__all__ = ["name_lowered_static_calls"]

_CALL_RE = re.compile(
    r"(?<![\w.:>])(?:::\s*)?(?:[A-Za-z_]\w*\s*::\s*)*?(?P<owner>[A-Za-z_]\w*)\s*::\s*(?P<member>[A-Za-z_]\w*)\s*(?=\()"
)


def name_lowered_static_calls(preprocessor: Any, code: str) -> str:
    """``code`` with each such call of a structure's only static member function of that name written as a free call."""

    if "::" not in code:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    calls = [
        match
        for match in _CALL_RE.finditer(masked)
        if f"{match.group('owner')}__{match.group('member')}" in masked
    ]
    if not calls:
        return code
    data_structs = {
        struct.name
        for struct in preprocessor._find_concrete_struct_definitions(code)
        if not struct.methods and not struct.template_methods
    }
    lowered: dict[str, list[Any]] = {}
    for definition in preprocessor._find_non_template_function_definitions(
        code, preprocessor._find_template_declaration_spans(code)
    ):
        lowered.setdefault(definition.name, []).append(definition)
    replacements = []
    for match in calls:
        name = f"{match.group('owner')}__{match.group('member')}"
        definitions = lowered.get(name, [])
        if match.group("owner") not in data_structs or len(definitions) != 1:
            continue
        header = masked[definitions[0].span[0] : definitions[0].body_span[0]]
        if re.search(r"\bself\b", header) or any(
            other.startswith(f"{name}__") for other in lowered
        ):
            # Not static, or one of several overloads.
            continue
        replacements.append((*match.span(), name))
    return preprocessor._apply_text_replacements(code, replacements)
