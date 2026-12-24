"""The argument types of a call that a constrained function template may bind."""

from __future__ import annotations

from typing import Any, Sequence

from .member_address_types import decayed_member_array_type

__all__ = ["constrained_call_argument_types"]


def constrained_call_argument_types(
    preprocessor: Any, call: Any, views: Sequence[Any], context: Any
) -> list[str | None]:
    """The type of each argument of ``call``, or ``None`` where it is not known.

    ``views`` are the buffer element, variable and struct field types visible at the call. ``Key(value)`` with
    ``using Key = ushort;`` in the calling body is a conversion to ``ushort``, so an argument that has no type as
    written is read again with the aliases visible at the call resolved.
    """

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
        if argument_type is not None and argument_type.endswith("]"):
            # `message->text` is an array where the message is; the parameter it is passed to is a pointer.
            decayed = decayed_member_array_type(preprocessor, argument.strip(), *views)
            argument_type = argument_type if decayed is None else decayed
        if argument_type is not None and context.source_type_aliases:
            # The instantiation is written outside the body that declares `Wide`: `static_cast<Wide>(x)` is a `float`.
            argument_type = preprocessor._resolve_type_aliases_at(
                argument_type, context.source_type_aliases, call.argument_open
            )
        types.append(argument_type)
    return types
