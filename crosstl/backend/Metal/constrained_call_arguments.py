"""The argument types of a call that a constrained function template may bind."""

from __future__ import annotations

import re
from typing import Any, Sequence

from .class_scope_calls import class_scope_views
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
        if argument_type is None:
            argument_type = _static_member_type(
                preprocessor, argument, context.structs_by_name
            ) or _functor_result_type(
                preprocessor, argument, infer, context.structs_by_name
            )
        if argument_type is not None and argument_type.endswith("]"):
            # `message->text` is an array where the message is; the parameter it is passed to is a pointer.
            decayed = decayed_member_array_type(preprocessor, argument.strip(), *views)
            argument_type = argument_type if decayed is None else decayed
        if argument_type is not None and context.source_type_aliases:
            # The instantiation is written outside the body that declares `Wide`: `static_cast<Wide>(x)` is a `float`.
            argument_type = preprocessor._resolve_type_aliases_at(
                argument_type, context.source_type_aliases, call.argument_open
            )
        aliases = preprocessor._instantiated_aliases
        if aliases is not None and argument_type is not None and "<" in argument_type:
            # A static member of `Sum<half>` is declared `accum_t<half>`, which names `float`.
            argument_type = aliases.expand(argument_type)
        types.append(argument_type)
    return types


def _functor_result_type(
    preprocessor: Any, argument: str, infer: Any, structs_by_name: Any
) -> str | None:
    """The type of ``op(a, b)`` for an object ``op`` whose call operators all return one type."""
    called = re.match(r"\s*([A-Za-z_]\w*)\s*(?=\()", argument)
    if called is None:
        return None
    close = preprocessor._find_matching_delimiter(argument, called.end(), "(", ")")
    struct = structs_by_name.get(infer(called.group(1)))
    if close is None or argument[close + 1 :].strip() or struct is None:
        return None
    if any(method.is_operator_call for method in struct.template_methods):
        return None
    results = {
        preprocessor._canonicalize_struct_scoped_type(
            method.return_type, struct, structs_by_name
        )
        for method in struct.methods
        if method.is_operator_call
    }
    return results.pop() if len(results) == 1 else None


def _static_member_type(
    preprocessor: Any, argument: str, structs_by_name: Any
) -> str | None:
    """The type of ``Sum_float::init``, a static data member of a concrete structure or one member lowering removed."""
    named = re.fullmatch(
        r"((?:[A-Za-z_]\w*\s*::\s*)*([A-Za-z_]\w*))\s*::\s*([A-Za-z_]\w*)",
        argument.strip(),
    )
    if named is None:
        return None
    struct = structs_by_name.get(named.group(2))
    members = [
        member
        for member in getattr(struct, "data_members", None) or ()
        if member.name == named.group(3)
    ]
    elided = preprocessor._elided_static_members.get(
        (re.sub(r"\s+", "", named.group(1)), named.group(3))
    )
    if elided is not None:
        members.append(elided[0])
    for member in members:
        words = member.type_text.split()
        if "static" in words and not member.array_suffix:
            return " ".join(
                word
                for word in words
                if word not in {"static", "constexpr", "constant", "const"}
            )
    return None
