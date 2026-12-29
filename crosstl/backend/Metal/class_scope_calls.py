"""Calls of function templates in constructors and member initializers.

Member functions leave their structure before function templates are instantiated, and the calls in them are found in
the functions they become. Constructors and data members stay in the structure::

    struct Loader {
        static constant constexpr const short word_bytes = bytes_per_word();
        int pitch;
        Loader(int ld) thread : pitch(ld * bytes_per_word<16>()) {}
    };

:func:`class_scope_definitions` gives the parts of each structure that hold such calls in the form of functions, so
that the instantiation passes look there too: a constructor with its parameters, whose body starts at the member
initializers, and each run of data members as a function without parameters. :func:`class_scope_views` types the names
a call there can use: the data members, the parameters and the locals of the constructor.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .preprocessing.lazy_type_views import LazyTypeView
from .preprocessing.support import _MetalFunctionDefinition

__all__ = [
    "class_scope_definitions",
    "class_scope_views",
    "definitions_with_calls",
    "with_class_scope_spans",
]

_STATIC_CONSTANT_RE = re.compile(
    r"\bstatic\b(?=[^;(){}=]*\bconstexpr\b)[^;(){}=]*=[^;]*;"
)


def _constructor(preprocessor, code: str, struct, span) -> _MetalFunctionDefinition:
    start, end = span
    opening = code.find("(", start, end)
    closing = preprocessor._find_matching_delimiter(code, opening, "(", ")")
    body = end if closing is None else closing + 1
    while body < end and code[body] not in ":{":
        body += 1
    return _MetalFunctionDefinition(struct.name, (start, end), (body + 1, end), False)


def _static_constants(code: str, start: int, end: int, members) -> list:
    """The spans of the ``static constexpr`` data members outside ``members``."""
    return [
        match.span()
        for match in _STATIC_CONSTANT_RE.finditer(code, start, end)
        if not any(first <= match.start() < last for first, last in members)
    ]


def class_scope_definitions(preprocessor, code: str) -> list[_MetalFunctionDefinition]:
    """The constructors and data members of the concrete structures of ``code`` that hold a call."""
    structs = preprocessor._concrete_struct_snapshot(code)
    definitions = []
    for index, struct in enumerate(structs):
        start, end = struct.body_span
        members = [method.span for method in struct.methods + struct.template_methods]
        # The snapshot is in source order, so all nested declarations follow
        # their owner and precede the first declaration outside its body.
        for inner in range(index + 1, len(structs)):
            span = structs[inner].span
            if span[0] >= end:
                break
            if start <= span[0] and span[1] <= end:
                members.append(span)
        for constructor in struct.constructors:
            if constructor.span is not None:
                members.append(constructor.span)
            if constructor.span is not None and not constructor.template_parameters:
                definitions.append(
                    _constructor(preprocessor, code, struct, constructor.span)
                )
        # The passes that compute constants read the template-ids in static constants themselves.
        members += _static_constants(code, start, end, members)
        for member_start, member_end in [*sorted(members), (end, end)]:
            if "(" in code[start:member_start]:
                span = (start, member_start)
                definitions.append(_MetalFunctionDefinition("", span, span, False))
            start = max(start, member_end)
    return sorted(definitions, key=lambda definition: definition.span)


def definitions_with_calls(preprocessor, code: str, template_spans) -> list:
    """The function definitions of ``code`` and the class scope definitions."""
    functions = preprocessor._find_non_template_function_definitions(
        code, template_spans
    )
    return functions + class_scope_definitions(preprocessor, code)


def with_class_scope_spans(preprocessor, code: str, reachable):
    """``reachable`` function spans with those of the class scope added; ``None`` stands for the whole source."""
    if reachable is None:
        return None
    scopes = class_scope_definitions(preprocessor, code)
    return sorted({*reachable, *(definition.span for definition in scopes)})


def _overlay(names: dict, view: Any) -> LazyTypeView:
    """``view`` with the types of ``names`` in front of its own."""

    def entry(name):
        found = names.get(name) if name in names else view.get(name)
        return None if found is None else (name, found)

    return LazyTypeView([*names, *(name for name in view if name not in names)], entry)


def class_scope_views(
    preprocessor: Any, structs: Sequence[Any], position: int, views: Sequence[Any]
) -> Sequence[Any]:
    """The buffer, variable and field ``views`` at ``position``, with the names of the class scope it lies in."""
    owners = [
        struct
        for struct in structs
        if struct.body_span[0] <= position < struct.body_span[1]
    ]
    if not owners:
        return views
    owner = min(owners, key=lambda struct: struct.body_span[1] - struct.body_span[0])
    declared = dict(owner.data_member_types)
    for constructor in owner.constructors:
        if constructor.span and constructor.span[0] <= position < constructor.span[1]:
            declared.update(zip(constructor.param_names, constructor.param_types))
            found = preprocessor._collect_local_variable_types(constructor.body, [])
            declared.update((name, entries[-1][1]) for name, entries in found.items())
    buffers: dict[str, Any] = {}
    variables: dict[str, Any] = {}
    for name, declared_type in declared.items():
        element, bracket, extents = str(declared_type).partition("[")
        buffers[name] = preprocessor._pointer_or_array_parameter_type(
            f"{element} {name}{bracket}{extents}"
        )
        variables[name] = (
            preprocessor._normalize_inferred_type(str(declared_type))
            if buffers[name] is None
            else None
        )
    fields = preprocessor._struct_field_types_at(
        {name: [(0, found)] for name, found in variables.items() if found is not None},
        {struct.name: struct for struct in structs},
        position,
    )
    fields["this->"] = dict(owner.data_member_types)
    return (
        _overlay(buffers, views[0]),
        _overlay(variables, views[1]),
        _overlay(fields, views[2]),
    )
