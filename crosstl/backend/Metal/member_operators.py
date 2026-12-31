"""Operators a structure defines for itself, such as ``V operator+(V other) const`` and ``friend V operator*(V, float)``.

``a + b`` with ``a`` of such a structure means ``a.operator+(b)`` ([over.match.oper]/3). The parser skips an operator
that is a member, so ``a + b`` stayed the built-in operator: HLSL added the members of the two structures, whatever
the operator's body did, and Apple's compiler has no ``+`` for them.

:func:`name_member_operators` gives the member a name and writes a free operator that calls it,
:mod:`.concrete_free_operators` turns that into the helper an expression resolves to by the types of its operands::

    struct V { V operator+(V b) const { ... } };

    struct V { V crosstl_operator_add(V b) const { ... } };
    inline V operator+(V crosstl_left, V b) { return crosstl_left.crosstl_operator_add(b); }

A friend defined in the structure is a free operator already and moves behind it. A compound assignment that
returns ``*this`` becomes a member without a result, whose free operator returns the updated operand.
:func:`return_nothing_when_discarded` does the same for a named member, ``thread V& add(V b)``, whose result no call
uses. An operator none of this covers stays in place, and the importer refuses an expression that needs it
(``dropped_operators`` of the structure).
"""

from __future__ import annotations

import re
from typing import Any, Sequence, Tuple

from .concrete_free_operators import materialize_concrete_free_operators
from .free_operator_names import (
    OPERATOR_TOKEN,
    STEP_OPERATORS,
    UNARY_OPERATORS,
    operator_label,
    updates_its_operand,
)

__all__ = ["name_member_operators", "return_nothing_when_discarded"]

Edit = Tuple[int, int, str]

_OPERATOR_RE = re.compile(rf"\boperator\s*(?P<operator>{OPERATOR_TOKEN})\s*\(")
_EXPLICIT_CALL_RE = re.compile(
    r"(?P<access>(?<=[\w)\]])\s*(?:\.|->)\s*)operator\s*"
    rf"(?P<operator>{OPERATOR_TOKEN})\s*(?=\()"
)
_SPECIFIERS_RE = re.compile(r"\b(?:friend|constexpr|inline|static)\b")
_ADDRESS_SPACES_RE = re.compile(r"\b(?:device|constant|threadgroup|thread)\b")
_RETURN_THIS_RE = re.compile(r"\breturn\s*\(?\s*\*\s*this\s*\)?\s*;")
_DEFINED_RE = re.compile(
    r"\s*(?:(?:const|volatile|noexcept|device|constant|threadgroup|thread)\b\s*)*\{"
)
_LEFT = "crosstl_left"


def _without_returned_object(
    preprocessor: Any, return_type: str, body: str, copied: str = ""
) -> str | None:
    """``body`` returning nothing in place of ``*this``, or ``None`` when it returns anything else.

    ``copied`` is the structure when a copy of ``*this`` counts as well.
    """
    if return_type == "void":
        return body
    masked = preprocessor._mask_comments_and_literals(body)
    returned = list(_RETURN_THIS_RE.finditer(masked))
    if (
        not ("&" in return_type or copied and return_type == copied)
        or not returned
        or masked[returned[-1].end() :].strip()
        or len(returned) != len(re.findall(r"\breturn\b", masked))
    ):
        return None
    edits = [(match.start(), match.end(), "return;") for match in returned[:-1]]
    edits.append((returned[-1].start(), returned[-1].end(), ""))
    return preprocessor._apply_text_replacements(body, edits)


def _operator_edits(
    preprocessor: Any, code: str, masked: str, struct: Any, match: re.Match[str]
) -> tuple[Edit, str] | None:
    """``(edit of the member, free operator)`` for the operator ``struct`` defines at ``match``, or ``None``."""
    start, end = struct.body_span
    head = max(masked.rfind(mark, start, match.start()) for mark in ";{}") + 1
    head = max(head, start)
    prefix = masked[head : match.start()]
    if re.search(r"\btemplate\b|::\s*\Z|[=(]", prefix):
        return None
    label = re.match(r"\s*(?:public|private|protected)\s*:", prefix)
    head += label.end() if label else len(prefix) - len(prefix.lstrip())
    close = preprocessor._find_matching_delimiter(code, match.end() - 1, "(", ")")
    brace = -1 if close is None else masked.find("{", close, end)
    if brace < 0:
        return None
    finish = preprocessor._find_matching_brace(code, brace)
    tail = masked[close + 1 : brace].strip()
    if finish is None or ";" in tail:
        return None
    parameters = code[match.end() : close].strip()
    parameters = "" if parameters == "void" else parameters
    declared = [
        item for item in preprocessor._split_top_level_commas(parameters) if item
    ]
    friend = re.search(r"\bfriend\b", prefix) is not None
    head_text = code[head : match.start()]
    return_type = " ".join(_SPECIFIERS_RE.sub(" ", head_text).split())
    operator, body = match["operator"], code[brace + 1 : finish - 1]
    if not return_type or re.search(r"\bauto\b", return_type):
        return None
    if friend:
        free = (
            f"inline {return_type} operator{operator}({parameters}) {{{body}}}"
            if len(declared) in (1, 2)
            else None
        )
        return None if free is None else ((head, finish, ""), free)
    if len(declared) > 1 or (not declared and operator not in UNARY_OPERATORS):
        return None
    updating = updates_its_operand(operator, 1 + len(declared))
    if re.sub(r"\bconst\b|&", " ", _ADDRESS_SPACES_RE.sub(" ", tail)).strip():
        return None
    name = f"crosstl_operator_{operator_label(operator, 1 + len(declared))}"
    if operator in STEP_OPERATORS and declared:
        if "&" in return_type or re.search(r"\bconst\b", tail):
            return None
        member = f"{return_type} {name}() {{{body}}}"
        free = (
            f"inline {return_type} operator{operator}(thread {struct.name}& {_LEFT}, int crosstl_step) "
            f"{{ return {_LEFT}.{name}(); }}"
        )
        return (head, finish, member), free
    names = preprocessor._parameter_identifier_names(parameters)
    if len(names) != len(declared):
        return None
    if updating:
        value = _without_returned_object(preprocessor, return_type, body, struct.name)
        if value is None:
            return None
        member = f"void {name}({parameters}) {{{value}}}"
        free = (
            f"inline thread {struct.name}& operator{operator}("
            f"{', '.join([f'thread {struct.name}& {_LEFT}', *declared])}) "
            f"{{ {_LEFT}.{name}({', '.join(names)}); return {_LEFT}; }}"
        )
        return (head, finish, member), free
    if "&" in return_type:
        return None
    # The operand is a copy in thread memory, whichever address space the member is written for.
    const = "const " if re.search(r"\bconst\b", tail) else ""
    member = f"{return_type} {name}({parameters}) {const}{{{body}}}"
    left = ", ".join([f"{struct.name} {_LEFT}", *declared])
    free = (
        f"inline {return_type} operator{operator}({left}) "
        f"{{ return {_LEFT}.{name}({', '.join(names)}); }}"
    )
    return (head, finish, member), free


def name_member_operators(preprocessor: Any, code: str, structs: Sequence[Any]) -> str:
    """``code`` with the operators that its structures define as named members and free operators."""
    if "operator" not in code or _OPERATOR_RE.search(code) is None:
        return code
    masked = preprocessor._mask_comments_and_literals(code)
    edits: list[Edit] = []
    for struct in structs:
        found = {}
        for match in _OPERATOR_RE.finditer(masked, *struct.body_span):
            if _depth(masked, struct.body_span[0], match.start()):
                continue
            edit = _operator_edits(preprocessor, code, masked, struct, match)
            if edit is not None:
                # Overloads for other address spaces take the same operands.
                key = edit[1][: edit[1].index("{")]
                found.setdefault(key, []).append(edit)
        free = []
        for same in found.values():
            edits.extend((start, end, "") for (start, end, _text), _free in same[1:])
            edits.append(same[0][0])
            free.append(same[0][1])
        if free:
            close = masked.find(";", struct.span[1] - 1)
            if close >= 0:
                edits.append((close + 1, close + 1, "\n" + "\n".join(free)))
    if not edits:
        return code
    for match in _EXPLICIT_CALL_RE.finditer(masked):
        operands = masked[match.end() :].lstrip("( \t\n")
        arity = 1 if operands.startswith(")") else 2
        name = f"crosstl_operator_{operator_label(match['operator'], arity)}"
        edits.append((match.end("access"), match.end(), name))
    code = preprocessor._apply_text_replacements(code, sorted(edits))
    return materialize_concrete_free_operators(preprocessor, code)


def _depth(masked: str, start: int, position: int) -> int:
    return masked.count("{", start, position) - masked.count("}", start, position)


def return_nothing_when_discarded(
    preprocessor: Any, code: str, structs: Sequence[Any]
) -> str:
    """``code`` with ``thread S& f(...) { ...; return *this; }`` as ``void f(...)`` where every call discards it."""
    if "*" not in code or "return" not in code:
        return code
    masked, edits = None, []
    for struct in structs:
        for method in struct.methods:
            if "&" not in method.return_type or method.is_operator_call:
                continue
            body = _without_returned_object(
                preprocessor, method.return_type, method.body
            )
            if body is None:
                continue
            if masked is None:
                masked = preprocessor._mask_comments_and_literals(code)
            if not _calls_are_statements(preprocessor, masked, method.name, structs):
                continue
            start, end = method.span
            head = re.compile(rf"\b{re.escape(method.name)}\s*\(").search(
                masked, start, end
            )
            if head is None:
                continue
            brace = masked.index("{", head.end())
            edits.append((start, head.start(), "void "))
            edits.append((brace + 1, end - 1, body))
    if not edits:
        return code
    return preprocessor._apply_text_replacements(code, sorted(edits))


def _calls_are_statements(
    preprocessor: Any, masked: str, name: str, structs: Sequence[Any]
) -> bool:
    declared = {
        method.span
        for struct in structs
        for method in struct.methods
        if method.name == name
    }
    for call in re.finditer(rf"\b{re.escape(name)}\s*\(", masked):
        close = preprocessor._find_matching_delimiter(masked, call.end() - 1, "(", ")")
        if close is None:
            return False
        if _DEFINED_RE.match(masked, close + 1):  # In a structure template as well.
            continue
        head = max(masked.rfind(mark, 0, call.start()) for mark in ";{}") + 1
        if any(
            start <= call.start() < end for start, end in declared
        ) and not re.search(r"(?:\.|->)\s*\Z", masked[head : call.start()]):
            follows = masked[close + 1 :].lstrip()
            if not follows.startswith(";"):
                continue
        receiver = masked[head : call.start()]
        if not re.fullmatch(r"\s*(?:[\w\[\]\s]+(?:\.|->)\s*)*", receiver):
            return False
        if not masked[close + 1 :].lstrip().startswith(";"):
            return False
    return True
