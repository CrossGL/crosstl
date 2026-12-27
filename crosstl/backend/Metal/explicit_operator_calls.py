"""Calls that name ``operator()``, such as ``this->operator()(a, b)`` and ``op.operator()(a)``.

In a member function ``this->operator()(args)``, ``(*this)(args)`` and ``operator()(args)`` are one call
([class.mfct.non-static]/3, [over.call]/1), and ``x.operator()(args)`` calls the same overloads as ``x(args)``.
Struct-method lowering reads ``operator()(args)``, ``x(args)``, so the other spellings are reduced to them first.
"""

import re
from typing import Any, List, Set, Tuple

__all__ = ["index_dereferenced_functors", "shorten_explicit_operator_calls"]

_OPERATOR = r"operator\s*\(\s*\)\s*(?=\()"
_THIS_CALL_RE = re.compile(
    rf"\bthis\s*->\s*{_OPERATOR}|\(\s*\*\s*this\s*\)\s*(?:\.\s*{_OPERATOR}|(?=\())"
)
_OBJECT_CALL_RE = re.compile(rf"(?<=[\w\]])\s*\.\s*{_OPERATOR}")
_POINTER_CALL_RE = re.compile(rf"(?<![\w.>:])([A-Za-z_]\w*)\s*->\s*{_OPERATOR}")

_DEREFERENCED_CALL_RE = re.compile(
    r"(?<![\w)\]>])\(\s*\*\s*(?P<name>[A-Za-z_]\w*)\s*\)(?=\s*\()"
)


def shorten_explicit_operator_calls(code: str) -> str:
    """``code`` with each explicit call of ``operator()`` in the spelling that struct-method lowering reads."""
    if "operator" not in code:
        return code
    code = _THIS_CALL_RE.sub("operator()", code)
    code = _OBJECT_CALL_RE.sub("", code)
    return _POINTER_CALL_RE.sub(r"(*\1)", code)


def index_dereferenced_functors(
    preprocessor: Any,
    code: str,
    operator_call_structs: Set[str],
    struct_type_aliases: Any,
    skipped_spans: List[Tuple[int, int]],
) -> str:
    """``code`` with ``(*op)(args)`` as ``op[0](args)`` where ``op`` points to a structure with ``operator()``.

    Both name the pointed-to object ([expr.sub]) and the lowering of call sites reads the second. They are equally long,
    so positions in ``code`` stay valid. A pointer to a function keeps its call.
    """

    def index(match: "re.Match[str]") -> str:
        name = match.group("name")
        if preprocessor._containing_span(match.start(), skipped_spans) is not None:
            return match.group(0)
        declaration, struct_name = preprocessor._receiver_struct_type_at(
            code, name, match.start(), operator_call_structs, struct_type_aliases
        )
        if struct_name is None or declaration.raw_type_text.count("*") != 1:
            return match.group(0)
        return f"{name}[0]".ljust(len(match.group(0)))

    return _DEREFERENCED_CALL_RE.sub(index, code)
