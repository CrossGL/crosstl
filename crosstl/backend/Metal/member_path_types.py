"""Type a member that is reached through another member, ``pair.second.parts[1]``.

The type of ``pair.second`` is a struct, so the rest of the expression is typed as a member of an object of that struct
([expr.ref]). Overloads of a call with such an argument are chosen by it.
"""

from __future__ import annotations

import re
from typing import Any, Mapping

__all__ = ["member_of_member_type"]

_FIRST_MEMBER_RE = re.compile(
    r"(?P<object>[A-Za-z_]\w*)\s*(?P<access>\.|->)\s*(?P<member>[A-Za-z_]\w*)\s*(?=\.\s*[A-Za-z_])"
)
_STAND_IN = "__crosstl_member"


def member_of_member_type(
    pre: Any,
    expr: str,
    buffer_element_types: Any,
    local_variable_types: Mapping[str, str],
    struct_field_types: Mapping[str, Mapping[str, str]] | None,
    structs_by_name: Mapping[str, Any] | None,
) -> str | None:
    """The type of ``object.member.rest`` where ``member`` is an object of a concrete struct, or ``None``."""
    match = _FIRST_MEMBER_RE.match(expr)
    if match is None or struct_field_types is None or not structs_by_name:
        return None
    receiver = match["object"] + ("->" if match["access"] == "->" else "")
    declared = (struct_field_types.get(receiver) or {}).get(match["member"])
    if not declared or re.search(r"[*&\[]", declared):
        return None
    struct = structs_by_name.get(pre._normalize_inferred_type(declared))
    if struct is None or not struct.data_member_types:
        return None
    fields = {
        member: pre._canonicalize_struct_scoped_type(
            member_type, struct, structs_by_name
        )
        for member, member_type in struct.data_member_types.items()
    }
    return pre._infer_argument_type(
        _STAND_IN + expr[match.end() :],
        buffer_element_types,
        local_variable_types,
        {**struct_field_types, _STAND_IN: fields},
        structs_by_name,
    )
