"""Template members called on a value that has no name: ``make(2).scaled(1.0f)`` and ``Weights{2}.scaled(1.0f)``.

Struct-method lowering instantiates a template member where a variable is called, and the code generator resolves the
other calls on values (value_receiver_calls.py) after the templates are gone. It would call ``float scaled(int)`` for
``scaled(1.0f)`` where ``template <typename T> float scaled(T)`` is meant.
"""

from __future__ import annotations

import re
from typing import Any

from .call_result_types import infer_call_result_type
from .preprocessing.support import _MetalReceiverContract

__all__ = ["template_call_on_value"]

_QUALIFIERS = re.compile(r"\b(?:const|thread)\b|&")


def template_call_on_value(
    pre: Any,
    code: str,
    start: int,
    name: str,
    *,
    typing: dict[str, Any],
    rewriting: dict[str, Any],
    infer: dict[str, Any],
) -> tuple[int, str] | None:
    """The end and the lowered text of the member calls behind the call at ``start``, ``name(...).member(...)``.

    ``None`` when no template member is called there.
    """
    templates = rewriting["template_methods_by_struct"]
    structs = rewriting["rewrite_structs_by_name"]
    if not any(templates.values()):
        return None
    opening = _skip_space(code, start + len(name))
    if code[opening] not in "({" or pre._is_member_identifier_context(code, start):
        return None
    closer = ")" if code[opening] == "(" else "}"
    closing = pre._find_matching_delimiter(code, opening, code[opening], closer)
    if closing is None:
        return None
    call = _member_call(pre, code, closing + 1)
    if call is None:
        return None
    owner = name if name in structs else None
    if owner is None and closer == ")":
        owner = infer_call_result_type(
            pre,
            code[start : closing + 1],
            pre._call_result_scope,
            typing["local_variable_types"],
            structs,
        )
    if owner not in structs:
        return None
    value = name + _arguments(pre, code, opening, closing)
    found = None
    while call is not None and owner in structs:
        member, argument_open, explicit = call
        overloads = templates.get(owner, {}).get(member)
        method = rewriting["methods_by_struct"].get(owner, {}).get(member)
        if overloads and explicit is None:
            method = pre._select_concrete_method_for_call(
                code,
                structs[owner],
                member,
                argument_open,
                typing["buffer_element_types"],
                typing["local_variable_types"],
                typing["variable_types"],
                typing["structs_by_name"],
                allow_template_fallback=True,
                template_overloads=overloads,
                require_static=False,
                receiver_contract=_MetalReceiverContract(
                    struct_name=owner,
                    value_category="rvalue",
                    source_type=f"thread {owner}",
                ),
                call_start=start,
            )
        if method is not None and explicit is None:
            # The code generator resolves this one.
            argument_close = pre._find_matching_delimiter(code, argument_open, "(", ")")
            if argument_close is None:
                break
            value += f".{member}{_arguments(pre, code, argument_open, argument_close)}"
            behind, result = argument_close + 1, method.return_type
        elif overloads:
            lowered = pre._instantiate_template_member_call(
                code,
                structs[owner],
                overloads,
                receiver=value,
                arg_open=argument_open,
                **typing,
                **rewriting,
                **infer,
                explicit_template_arguments=explicit,
            )
            if lowered is None:
                break
            behind, value = found = lowered
            chosen = pre._instantiated_template_member_calls.get(
                value.partition("(")[0]
            )
            if chosen is None:
                break
            result = pre._replace_identifiers(chosen[1].return_type, chosen[2])
        else:
            break
        owner = _QUALIFIERS.sub("", result).strip()
        call = _member_call(pre, code, behind)
    return found


def _member_call(
    pre: Any, code: str, position: int
) -> tuple[str, int, list[str] | None] | None:
    """The member, the position of the arguments and the template arguments of ``.member(...)`` at ``position``."""
    position = _skip_space(code, position)
    if code[position : position + 1] != ".":
        return None
    position = _skip_space(code, position + 1)
    member, consumed = pre._read_identifier(code, position)
    if member == "template":
        position = _skip_space(code, position + consumed)
        member, consumed = pre._read_identifier(code, position)
    suffix = pre._member_template_call_suffix(code, position + consumed)
    return None if not member or suffix is None else (member, *suffix)


def _arguments(pre: Any, code: str, opening: int, closing: int) -> str:
    """The bracketed arguments between ``opening`` and ``closing``, with their own member calls lowered."""
    inside = pre._rewritten_call_arguments(code, opening, closing)
    if inside is None:
        inside = code[opening + 1 : closing]
    return f"{code[opening]}{inside}{code[closing]}"


def _skip_space(code: str, position: int) -> int:
    while position < len(code) and code[position].isspace():
        position += 1
    return position
