"""The argument types of a call that a constrained function template may bind."""

from __future__ import annotations

from typing import Any, Sequence

from .class_scope_calls import class_scope_views

__all__ = ["constrained_call_argument_types"]


def constrained_call_argument_types(
    preprocessor: Any, call: Any, views: Sequence[Any], context: Any
) -> list[str | None]:
    """The type of each argument of ``call``, or ``None`` where it is not known.

    ``views`` are the buffer element, variable and struct field types visible at the call. ``Key(value)`` with
    ``using Key = ushort;`` in the calling body is a conversion to ``ushort``, so an argument that has no type as
    written is read again with the aliases visible at the call resolved.
    """

    views = class_scope_views(
        preprocessor, context.structs_by_name.values(), call.argument_open, views
    )

    def infer(argument: str) -> str | None:
        return preprocessor._infer_argument_type(
            argument, *views, context.structs_by_name
        )

    types = []
    for argument in call.arguments:
        argument_type = infer(argument)
        if argument_type is None and context.source_type_aliases:
            resolved = preprocessor._resolve_type_aliases_at(
                preprocessor._strip_template_argument_comments(argument),
                context.source_type_aliases,
                call.argument_open,
            )
            argument_type = infer(resolved)
        types.append(argument_type)
    return types
