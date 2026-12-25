"""Temporaries with state whose call starts a ``return`` or an initializer.

``strided_indexer<2, uint>{dims, strides}(i)`` builds an object and calls it. The lowering of a member call passes the
object by reference, which needs a name. When the call comes first in its statement, nothing is evaluated before the
object is built ([expr.call]/8), so a declaration in front of the statement keeps the order::

    return strided_indexer_2_uint{dims, strides}(i) + 1;
    { strided_indexer_2_uint functor_1 = strided_indexer_2_uint{dims, strides}; return functor_1(i) + 1; }

A temporary elsewhere in an expression, such as in one branch of ``?:``, is left to the diagnostic of the call.
"""

import re
from typing import Any, List, Sequence, Tuple

__all__ = ["name_leading_functor_temporaries"]

_LEADING_CALL_RE = re.compile(
    r"\breturn\s+(?P<returned>[A-Za-z_]\w*)(?=\s*[({])"
    r"|(?<=[;{}:])\s*(?P<declaration>(?:const\s+)?[A-Za-z_]\w*\s+[A-Za-z_]\w*\s*=\s*)"
    r"(?P<initial>[A-Za-z_]\w*)(?=\s*[({])"
)


def name_leading_functor_temporaries(
    preprocessor: Any,
    code: str,
    structs: Sequence[Any],
    skipped_spans: List[Tuple[int, int]],
) -> str:
    """``code`` with a declaration for each such temporary of ``structs``."""
    functors = {
        struct.name: struct
        for struct in structs
        if struct.has_operator_call
        and (struct.data_member_names or struct.constructors)
    }
    if not functors:
        return code
    member_scopes = [struct.span for struct in structs]
    function_bodies = [
        span for struct in structs for span in struct.member_function_body_spans
    ]
    masked = preprocessor._mask_comments_and_literals(code)
    replacements: List[Tuple[int, int, str]] = []
    used = set(re.findall(r"\bfunctor_\d+\b", masked))
    position = 0
    for match in _LEADING_CALL_RE.finditer(masked):
        group = "returned" if match.group("returned") else "initial"
        struct = functors.get(match.group(group))
        if (
            struct is None
            or match.start() < position
            or preprocessor._containing_span(match.start(), skipped_spans) is not None
        ):
            continue
        if (
            group == "initial"
            and preprocessor._containing_span(match.start(), member_scopes) is not None
            and preprocessor._containing_span(match.start(), function_bodies) is None
        ):
            # The initializer of a data member.
            continue
        opening = match.end()
        while masked[opening].isspace():
            opening += 1
        call = preprocessor._temporary_functor_call(code, opening)
        end = masked.find(";", match.end())
        if (
            call is None
            or not call.argument_close < end
            or preprocessor._temporary_functor_is_stateless_default(code, struct, call)
        ):
            continue
        number = 1
        while f"functor_{number}" in used:
            number += 1
        name = f"functor_{number}"
        used.add(name)
        built = code[match.start(group) : call.constructor_close + 1]
        rest = f"{name}{code[call.constructor_close + 1 : end + 1]}"
        if group == "returned":
            start = match.start()
            text = f"{{ {struct.name} {name} = {built}; return {rest} }}"
        else:
            start = match.start("declaration")
            text = f"{struct.name} {name} = {built}; {code[start : match.start(group)]}{rest}"
        replacements.append((start, end + 1, text))
        position = end
    if not replacements:
        return code
    return preprocessor._apply_text_replacements(code, replacements)
