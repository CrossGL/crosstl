"""Calls of a structure's own ``operator[]``, such as ``range[i]`` with ``int operator[](int i) const``.

The same holds for ``matrix(row, column) = x`` with an ``operator()`` that returns a reference to an element. A call
operator that returns a value has its own lowering.

The importer lowers member functions to free functions from calls with a name and parentheses. ``x[i]`` with ``x`` of
such a structure means ``x.operator[](i)`` ([over.sub]/1), so each operator gets a named copy and the subscripts call
the copy. The operator itself stays in the structure: a subscript that no object could be found for is refused there.
"""

import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

__all__ = [
    "ELEMENT_METHOD",
    "SUBSCRIPT_METHOD",
    "VALUE_SUBSCRIPT_RE",
    "drop_lowered_operators",
    "name_element_operators",
    "written_method_name",
]

SUBSCRIPT_METHOD = "crosstl_subscript"
ELEMENT_METHOD = "crosstl_element"
_OPERATOR_RE = re.compile(r"\boperator\s*\[\s*\]")
_EXPLICIT_CALL_RE = re.compile(r"(?<=[.>])\s*operator\s*\[\s*\]\s*(?=\()")
_CALL_OPERATOR_RE = re.compile(r"\boperator\s*\(\s*\)(?=\s*\()")
# ``(*this)(row, column)``, which the member lowering has written as ``operator()(row, column)`` before.
_THIS_ELEMENT_RE = re.compile(
    r"(?:\(\s*\*\s*this\s*\)|(?:\bthis\s*->\s*|(?<![\w.>:]))operator\s*\(\s*\))\s*\("
)
_SUBSCRIPT_RE = re.compile(
    r"(?<![\w.>:])(?P<path>[A-Za-z_]\w*(?:\s*\.\s*[A-Za-z_]\w*)*|\(\s*\*\s*this\s*\))\s*(?P<open>\[)(?!\[)"
)
_ELEMENT_RE = re.compile(
    r"(?<![\w.>:])(?P<path>[A-Za-z_]\w*(?:\s*\.\s*(?!operator\b)[A-Za-z_]\w*)*)\s*"
    r"(?:\.\s*operator\s*\(\s*\)\s*)?\("
)
# What stands before the name in ``Matrix m(...)``, which declares it.
_DECLARED_TYPE_RE = re.compile(
    r"(?!(?:return|else|do|case)\b)\b[A-Za-z_]\w*\s*(?:>\s*)?[&*]?\s*\Z"
)
# Subscripts of values whose structure the text does not name.
VALUE_SUBSCRIPT_RE = re.compile(r"\)\s*\[(?!\[)|\bauto\b")
_VALUE_QUALIFIERS_RE = re.compile(
    r"\b(?:const|constexpr|thread|threadgroup|device|constant)\b|&"
)

Edit = Tuple[int, int, str]


def name_element_operators(
    preprocessor: Any, code: str, structs: Sequence[Any], type_aliases: Any
) -> str:
    """``code`` with the elements ``range[i]`` and ``matrix(row, column)`` of objects as calls of a named member."""
    named = _name_subscripts(preprocessor, code, structs, type_aliases)
    if named != code:
        return named
    return _name_element_calls(preprocessor, code, structs, type_aliases)


def _name_subscripts(
    preprocessor: Any, code: str, structs: Sequence[Any], type_aliases: Any
) -> str:
    """``code`` with the subscripts of objects whose structure declares ``operator[]`` as calls of a named member."""
    if _OPERATOR_RE.search(code) is None:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    owners = {
        struct.name: copies
        for struct in structs
        if (copies := _named_copies(preprocessor, code, struct, ignored, _OPERATOR_RE))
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


def _name_element_calls(
    preprocessor: Any, code: str, structs: Sequence[Any], type_aliases: Any
) -> str:
    """``code`` with ``matrix(row, column)`` as the call of a named member where the operator returns a reference."""
    if _CALL_OPERATOR_RE.search(code) is None:
        return code
    ignored = preprocessor._find_comment_and_literal_spans(code)
    owners = {}
    for struct in structs:
        copies = _named_copies(
            preprocessor, code, struct, ignored, _CALL_OPERATOR_RE, ELEMENT_METHOD
        )
        if any(
            copy.partition(ELEMENT_METHOD)[0].rstrip().endswith("&")
            for *_place, copy in copies
        ):
            owners[struct.name] = copies
    if not owners:
        return code
    skipped = sorted(ignored + preprocessor._find_template_declaration_spans(code))
    by_name = {struct.name: struct for struct in structs}
    edits: List[Edit] = []
    for match in _ELEMENT_RE.finditer(code):
        if preprocessor._containing_span(
            match.start(), skipped
        ) is not None or _DECLARED_TYPE_RE.search(
            code[max(0, match.start() - 200) : match.start()]
        ):
            continue
        path = re.sub(r"\s+", "", match.group("path"))
        owner = _path_struct(
            preprocessor, code, path, match.start(), by_name, type_aliases
        )
        if owner in owners:
            edits.append((*match.span(), f"{path}.{ELEMENT_METHOD}("))
    for struct in structs:
        if struct.name not in owners:
            continue
        for match in _THIS_ELEMENT_RE.finditer(code, *struct.body_span):
            head = code[struct.body_span[0] : match.start()]
            # Outside a function's braces, ``operator()(`` declares the operator.
            if (
                head.count("{") > head.count("}")
                and preprocessor._containing_span(match.start(), skipped) is None
            ):
                edits.append((*match.span(), f"this->{ELEMENT_METHOD}("))
    if not edits:
        return code
    for struct in structs:
        if struct.name in owners and all(
            method.name != ELEMENT_METHOD for method in struct.methods
        ):
            edits += owners[struct.name]
    return preprocessor._apply_text_replacements(code, edits)


def written_method_name(name: str) -> str:
    """The name that the source has for the method ``name``."""
    if name == ELEMENT_METHOD:
        return "operator()"
    return "operator[]" if name == SUBSCRIPT_METHOD else name


def drop_lowered_operators(functions: Sequence[str], code: str) -> List[str]:
    """``functions`` without the named operators that ``code`` has from an earlier round of member lowering.

    The operator stays in its structure, so each round copies it again.
    """
    return [
        function
        for function in functions
        if not (SUBSCRIPT_METHOD in function or ELEMENT_METHOD in function)
        or function.strip() not in code
    ]


def _named_copies(
    preprocessor: Any,
    code: str,
    struct: Any,
    ignored: Sequence[Tuple[int, int]],
    operator: "re.Pattern[str]",
    name: str = SUBSCRIPT_METHOD,
) -> List[Edit]:
    """Insertions that give each ``operator`` that ``struct`` defines a copy called ``name``."""
    start, end = struct.body_span
    copies: List[Edit] = []
    for match in operator.finditer(code, start, end):
        before = code[start : match.start()]
        if preprocessor._containing_span(
            match.start(), ignored
        ) is not None or before.count("{") != before.count("}"):
            continue
        head = max(code.rfind(";", start, match.start()), start - 1)
        head = max(code.rfind("}", start, match.start()), head) + 1
        brace = code.find("{", match.end(), end)
        close = None if brace < 0 else preprocessor._find_matching_brace(code, brace)
        if close is None or ";" in code[match.end() : brace]:
            continue
        definition = f"{code[head:match.start()]}{name}{code[match.end():close]}"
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
