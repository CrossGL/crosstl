"""Calls on what a reference accessor returns, such as ``matrix.row(1).at(0)`` and ``matrix[1][0]``.

An accessor call is written as the object that it returns (:mod:`.reference_accessor_values`), so ``matrix.row(1)`` is
``matrix.rows[(1)]``. A method called on that object has it as its receiver, with the ``const`` and the address space of
the reference.
"""

from __future__ import annotations

import re

from .receiver_overloads import argument_count, overloads_for_object

__all__ = ["call_on_accessor_result"]

_CALL_RE = re.compile(r"\s*\.\s*(?P<name>[A-Za-z_]\w*)\s*\(")
_QUALIFIER_RE = re.compile(
    r"\b(?:const|volatile|inline|static|thread|threadgroup|device|constant)\b|&"
)


def call_on_accessor_result(preprocessor, code, call_start, end, accessor, place):
    """The rewrite ``(end, text)`` of the method call at ``end`` on ``place``, which ``accessor`` returned.

    ``None`` when no such call follows or its method is not known: the text after ``end`` then stays as it is.
    """
    match = _CALL_RE.match(code, end)
    if match is None:
        return None
    struct = preprocessor._member_structs.get(
        _QUALIFIER_RE.sub("", accessor.return_type).strip()
    )
    if struct is None:
        return None
    arg_open = match.end() - 1
    receiver = preprocessor._receiver_contract_from_type_text(
        accessor.return_type, struct.name
    )
    count = argument_count(preprocessor, code, arg_open)
    if count is None:
        return None
    selected = overloads_for_object(
        preprocessor, struct, match["name"], count, receiver
    )
    if len(selected) != 1:
        return None
    method = selected[0]
    if preprocessor._method_returns_lvalue_reference(method):
        return preprocessor._build_direct_reference_accessor_rewrite(
            code,
            struct,
            method,
            receiver=place,
            arg_open=arg_open,
            call_start=call_start,
            enclosing_return_type="",
        )
    return preprocessor._build_instance_call_rewrite(
        code, place, method, arg_open, struct_name=struct
    )
