"""Calls of a structure's own ``operator[]``, such as ``range[i]`` with ``int operator[](int i) const``.

The importer lowers member functions to free functions from calls with a name and parentheses. ``x[i]`` with ``x`` of
such a structure means ``x.operator[](i)`` ([over.sub]/1), so each operator gets a named copy and the subscripts call
the copy. The operator itself stays in the structure: a subscript that no object could be found for is refused there.
"""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "SUBSCRIPT_METHOD",
    "VALUE_SUBSCRIPT_RE",
    "drop_lowered_operators",
    "name_subscript_operators",
]

SUBSCRIPT_METHOD = "crosstl_subscript"
_OPERATOR_RE = re.compile(r"\boperator\s*\[\s*\]")
_EXPLICIT_CALL_RE = re.compile(r"(?<=[.>])\s*operator\s*\[\s*\]\s*(?=\()")
_SUBSCRIPT_RE = re.compile(
    r"(?<![\w.>:])(?P<path>[A-Za-z_]\w*(?:\s*\.\s*[A-Za-z_]\w*)*|\(\s*\*\s*this\s*\))\s*(?P<open>\[)(?!\[)"
)
# Subscripts of values whose structure the text does not name.
VALUE_SUBSCRIPT_RE = re.compile(r"\)\s*\[(?!\[)|\bauto\b")
_VALUE_QUALIFIERS_RE = re.compile(
    r"\b(?:const|constexpr|thread|threadgroup|device|constant)\b|&"
)

Edit = Tuple[int, int, str]


def name_subscript_operators(
    preprocessor: Any, code: str, structs: Sequence[Any], type_aliases: Any
) -> str:
    """``code`` with the subscripts of objects whose structure declares ``operator[]`` as calls of a named member."""
    if _OPERATOR_RE.search(code) is None:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    owners = {
        struct.name: copies
        for struct in structs
        if (copies := _named_copies(preprocessor, code, struct, ignored))
    }
    if not owners:
        return code
    skipped = sorted(ignored + preprocessor._find_template_declaration_spans(code))
    by_name = {struct.name: struct for struct in structs}
    copies = [
        edit
        for struct in structs
        if struct.name in owners
        and all(method.name != SUBSCRIPT_METHOD for method in struct.methods)
        for edit in owners[struct.name]
    ]
    edits: List[Edit] = []
    for match in _SUBSCRIPT_RE.finditer(code):
        if preprocessor._containing_span(match.start(), skipped) is not None:
            continue
        path = re.sub(r"\s+", "", match.group("path"))
        if path == "(*this)":
            owner = _enclosing_struct(match.start(), structs)
            call = f"this->{SUBSCRIPT_METHOD}("
        else:
            owner = _path_struct(
                preprocessor, code, path, match.start(), by_name, type_aliases
            )
            call = f"{path}.{SUBSCRIPT_METHOD}("
        if owner not in owners:
            continue
        end = preprocessor._find_matching_delimiter(code, match.start("open"), "[", "]")
        if end is None:
            continue
        edits.append((match.start(), match.end(), call))
        edits.append((end, end + 1, ")"))
    for match in _EXPLICIT_CALL_RE.finditer(code):
        if preprocessor._containing_span(match.start(), skipped) is None:
            edits.append((*match.span(), SUBSCRIPT_METHOD))
    if not edits and VALUE_SUBSCRIPT_RE.search(code) is not None:
        # The code generator finds the operator of ``(a + b)[1]``. A reference it cannot carry.
        copies = [edit for edit in copies if "&" not in edit[2].partition("(")[0]]
    elif not edits:
        return code
    return (
        preprocessor._apply_text_replacements(code, copies + edits)
        if copies or edits
        else code
    )


def drop_lowered_operators(functions: Sequence[str], code: str) -> List[str]:
    """``functions`` without the named operators that ``code`` has from an earlier round of member lowering.

    The operator stays in its structure, so each round copies it again.
    """
    return [
        function
        for function in functions
        if SUBSCRIPT_METHOD not in function or function.strip() not in code
    ]


def _named_copies(
    preprocessor: Any, code: str, struct: Any, ignored: Sequence[Tuple[int, int]]
) -> List[Edit]:
    """Insertions that give each ``operator[]`` that ``struct`` defines a copy with a name."""
    start, end = struct.body_span
    copies: List[Edit] = []
    for match in _OPERATOR_RE.finditer(code, start, end):
        if preprocessor._containing_span(match.start(), ignored) is not None:
            continue
        head = max(code.rfind(";", start, match.start()), start - 1)
        head = max(code.rfind("}", start, match.start()), head) + 1
        brace = code.find("{", match.end(), end)
        close = None if brace < 0 else preprocessor._find_matching_brace(code, brace)
        if close is None or ";" in code[match.end() : brace]:
            continue
        definition = (
            f"{code[head:match.start()]}{SUBSCRIPT_METHOD}{code[match.end():close]}"
        )
        copies.append((close, close, definition))
    return copies


def _enclosing_struct(position: int, structs: Sequence[Any]) -> Optional[str]:
    around = [
        struct
        for struct in structs
        if struct.body_span[0] <= position < struct.body_span[1]
    ]
    return max(around, key=lambda struct: struct.body_span[0]).name if around else None


def _path_struct(
    preprocessor: Any,
    code: str,
    path: str,
    position: int,
    by_name: Dict[str, Any],
    type_aliases: Any,
) -> Optional[str]:
    """The structure that ``path``, such as ``range`` or ``state.range``, is an object of."""
    receiver, *members = path.split(".")
    declaration, owner = preprocessor._receiver_struct_type_at(
        code, receiver, position, set(by_name), type_aliases
    )
    if owner is None or "*" in declaration.raw_type_text:
        return None
    if re.match(r"\s*\[", code[declaration.declaration_end :]) is not None:
        return None
    for member in members:
        member_type = by_name[owner].data_member_types.get(member, "")
        owner = _VALUE_QUALIFIERS_RE.sub("", member_type).strip()
        if owner not in by_name:
            return None
    return owner
