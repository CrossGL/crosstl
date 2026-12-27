"""Function templates overloaded on the address space of a pointer.

A helper that reads through a pointer needs one overload for each address space it is called with, because address
spaces do not convert::

    template <typename T> T value_at(constant void* p, long offset) { return *(constant T*)((constant char*)p + offset); }
    template <typename T> T value_at(device const void* p, long offset) { ... }

``value_at<float>(input, i)`` names both, and the pointer it passes selects one. A generic CrossGL function has no
address spaces, so the constrained call pass, which knows the argument types, instantiates such templates as carriers
(constrained_call_carriers.py). Two templates of one name are such overloads when their parameter lists are the same
apart from address spaces and ``const``.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

from .struct_instance_parameters import template_parameter_list

__all__ = [
    "address_space_overload_names",
    "as_void_pointer",
    "without_void_pointer_conversions",
]

_SPACES = ("device", "constant", "threadgroup", "thread")
_QUALIFIERS = re.compile(r"\b(?:device|constant|threadgroup|thread|const)\b")


def address_space_overload_names(
    preprocessor: Any, code: str, templates: Sequence[Any]
) -> set[str]:
    """Names in ``templates`` that several templates share whose parameters differ in address spaces only."""

    by_name: dict[str, list[Any]] = {}
    for template in templates:
        by_name.setdefault(template.name, []).append(template)
    masked = None
    names = set()
    for name, overloads in by_name.items():
        if len(overloads) < 2:
            continue
        if masked is None:
            masked = preprocessor._mask_comments_and_literals(code)
        shapes: dict[tuple[str, ...], set[tuple[str, ...]]] = {}
        for template in overloads:
            header = masked[
                template.span[1] - len(template.source) : template.body_start
            ]
            parameters = preprocessor._split_top_level_commas(
                template_parameter_list(preprocessor, header, name) or ""
            )
            spaces = tuple(
                " ".join(space for space in _SPACES if re.search(rf"\b{space}\b", item))
                for item in parameters
            )
            shape = tuple(
                # The type without its qualifiers and without the parameter's name.
                re.sub(r"\s+|[A-Za-z_]\w*\s*$", "", _QUALIFIERS.sub(" ", item))
                for item in parameters
            )
            shapes.setdefault(shape, set()).add(spaces)
        if any(len(spaces) > 1 for spaces in shapes.values()):
            names.add(name)
    return names


def as_void_pointer(pointer_type: str) -> str:
    """The pointer to ``void`` that ``device const char*`` converts to, or a type that is no such pointer unchanged."""

    match = re.fullmatch(r"(?P<pointee>[^*&]+)\*(?:\s*const)?", pointer_type.strip())
    if match is None:
        return pointer_type
    kept = re.findall(
        r"\b(?:device|constant|threadgroup|thread|const|volatile)\b",
        match.group("pointee"),
    )
    return " ".join([*dict.fromkeys(kept), "void*"])


def without_void_pointer_conversions(
    preprocessor: Any,
    enabled: Sequence[tuple[Any, Any]],
    argument_types: Sequence[Any],
) -> list[tuple[Any, Any]]:
    """The candidates that convert no pointer to ``void*``, or every candidate when each of them does.

    A pointer that binds as it is outranks its conversion to ``void*`` ([over.ics.rank]/3).
    """

    def converts(template: Any) -> bool:
        parameters = preprocessor._template_function_parameter_text(template) or ""
        return any(
            re.search(r"\bvoid\s*(?:const\s*)?\*", parameter)
            and argument is not None
            and not re.search(r"\bvoid\b", argument)
            for parameter, argument in zip(
                preprocessor._split_top_level_commas(parameters), argument_types
            )
        )

    direct = [candidate for candidate in enabled if not converts(candidate[0])]
    return direct or list(enabled)
