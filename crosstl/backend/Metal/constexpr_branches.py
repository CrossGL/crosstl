"""Compile-time facts the Metal static-assertion pass needs from instantiated templates.

Two rules from C++17, which Metal Shading Language follows, decide whether a ``static_assert`` in a materialized
function template can be checked and whether it must be:

* ``decltype(local)::member`` and ``Owner::member`` name a static data member. When that member is a constant
  integral expression, so is the use ([expr.const]), so a ``constexpr`` local such as
  ``constexpr int stride = decltype(tile)::kElemsPerTile * 32;`` has a translation-time value.
* During the instantiation of a templated entity, the substatement an ``if constexpr`` discards is not instantiated
  ([stmt.if]/2), so a ``static_assert`` inside it is never evaluated. Outside a template a discarded statement is
  still fully checked, so callers only pass the bodies of materialized function templates.

The helpers work on text whose comments and literals the caller has masked with spaces (same length as the source).
Any construct they cannot delimit exactly is left alone, so the caller keeps evaluating, and refusing, as before.
"""

import re
from typing import Callable, List, Mapping, Optional, Sequence, Tuple

from .local_decltypes import substitute_local_decltypes

__all__ = [
    "discarded_constexpr_branch_spans",
    "keep_chosen_constexpr_branches",
    "substitute_static_member_constants",
]

Span = Tuple[int, int]

_IF_CONSTEXPR_RE = re.compile(r"(?<![\w:.])if\s+constexpr\s*\(")
_IF_RE = re.compile(r"if(?:\s+constexpr)?\s*\(")
_LOOP_RE = re.compile(r"(?:for|while|switch)\s*\(")
_DO_RE = re.compile(r"do(?!\w)")
_LABEL_RE = re.compile(r"(?:case|default|else)(?!\w)|[A-Za-z_]\w*\s*:(?!:)")
_ELSE_RE = re.compile(r"else(?![\w])")
_STATIC_MEMBER_RE = re.compile(
    r"(?<![\w:.])(?P<owner>[A-Za-z_]\w*(?:\s*<[^<>;(){}]*>)?"
    r"(?:\s*::\s*[A-Za-z_]\w*(?:\s*<[^<>;(){}]*>)?)*)\s*::\s*"
    r"(?P<member>[A-Za-z_]\w*)\b(?!\s*[(<])"
)
_INTEGER_RE = re.compile(r"\d+")
# Else-if chains deeper than this are not delimited.
_MAX_CHAIN_DEPTH = 64


def substitute_static_member_constants(
    expression: str,
    declared_types: Mapping[str, str],
    lookup: Callable[[str, str], Optional[str]],
) -> str:
    """Replace ``decltype(local)::member`` and ``Owner::member`` with the value of the static member.

    ``declared_types`` maps a visible local to its declared type, and ``lookup(owner, member)`` returns the folded
    value of a constant static data member, an integer literal optionally wrapped in a functional cast to the
    member's type, or ``None``. The owner may be a template-id such as ``Frag<float, 1>``. Only folded values are
    inserted, so no identifier from the owner's scope leaks into the caller's scope. A use followed by ``(`` or
    ``<`` names a function or template, never a data member, and stays untouched.
    """
    text = substitute_local_decltypes(expression, declared_types)
    if "::" not in text:
        return expression if text == expression else text

    pieces: List[str] = []
    cursor = 0
    for match in _STATIC_MEMBER_RE.finditer(text):
        owner = re.sub(r"\s*::\s*", "::", match.group("owner"))
        owner = re.sub(r"\s+", "", owner)
        value = lookup(owner, match.group("member"))
        if value is None:
            continue
        pieces.append(text[cursor : match.start()])
        pieces.append(value if _INTEGER_RE.fullmatch(value) else f"({value})")
        cursor = match.end()
    if not pieces:
        return text
    pieces.append(text[cursor:])
    return "".join(pieces)


def _skip_space(masked: str, index: int, end: int) -> int:
    while index < end and masked[index].isspace():
        index += 1
    return index


def _matching(masked: str, start: int, end: int, opener: str, closer: str) -> int:
    """Index just past the delimiter closing ``masked[start]``, or ``-1``."""
    depth = 0
    for index in range(start, end):
        character = masked[index]
        if character == opener:
            depth += 1
        elif character == closer:
            depth -= 1
            if depth == 0:
                return index + 1
    return -1


def _statement_end(masked: str, start: int, end: int, depth: int = 0) -> int:
    """End of the statement at ``start``, or ``-1`` when it cannot be delimited."""
    index = _skip_space(masked, start, end)
    if index >= end or depth > _MAX_CHAIN_DEPTH:
        return -1
    if masked[index] == "{":
        return _matching(masked, index, end, "{", "}")
    if index > 0 and (masked[index - 1].isalnum() or masked[index - 1] == "_"):
        return -1
    match = _IF_RE.match(masked, index, end)
    if match is None:
        return _unbranched_statement_end(masked, index, end, depth)
    condition_end = _matching(masked, match.end() - 1, end, "(", ")")
    if condition_end < 0:
        return -1
    then_end = _statement_end(masked, condition_end, end, depth + 1)
    if then_end < 0:
        return -1
    else_start, else_end = _else_branch(masked, then_end, end, depth + 1)
    if else_end == -2:
        return -1
    return then_end if else_start < 0 else else_end


def _unbranched_statement_end(masked: str, index: int, end: int, depth: int) -> int:
    """End of a loop, a ``switch`` or a statement that ends with ``;``, or ``-1``."""
    match = _LOOP_RE.match(masked, index, end)
    if match is not None:
        header_end = _matching(masked, match.end() - 1, end, "(", ")")
        return (
            -1 if header_end < 0 else _statement_end(masked, header_end, end, depth + 1)
        )
    match = _DO_RE.match(masked, index, end)
    if match is not None:
        body_end = _statement_end(masked, match.end(), end, depth + 1)
        if body_end < 0:
            return -1
        # `while (condition);`
        index = _skip_space(masked, body_end, end)
    elif _LABEL_RE.match(masked, index, end):
        return -1
    nesting = 0
    for position in range(index, end):
        character = masked[position]
        if character in "([{":
            nesting += 1
        elif character in ")]}":
            nesting -= 1
            if nesting < 0:
                return -1
        elif character == ";" and nesting == 0:
            return position + 1
    return -1


def _else_branch(masked: str, then_end: int, end: int, depth: int) -> Tuple[int, int]:
    """``(start, end)`` of the ``else`` substatement after ``then_end``; ``(-1, -1)`` when absent, ``(-1, -2)`` when it cannot be delimited."""
    index = _skip_space(masked, then_end, end)
    match = _ELSE_RE.match(masked, index, end)
    if match is None:
        return -1, -1
    statement_end = _statement_end(masked, match.end(), end, depth)
    if statement_end < 0:
        return -1, -2
    return _skip_space(masked, match.end(), end), statement_end


def discarded_constexpr_branch_spans(
    masked: str,
    regions: Sequence[Span],
    evaluate: Callable[[int, int], Optional[bool]],
) -> List[Span]:
    """Spans of the substatements each ``if constexpr`` in ``regions`` discards.

    ``evaluate(start, end)`` folds the condition text at ``masked[start:end]`` to ``True``/``False`` or returns ``None``. An
    ``if constexpr`` whose condition does not fold or whose branches cannot be delimited contributes nothing. Nested statements of a discarded branch are covered by
    its span. The result is sorted.
    """
    spans: List[Span] = []
    for region_start, region_end in sorted(regions):
        for match in _IF_CONSTEXPR_RE.finditer(masked, region_start, region_end):
            if any(start <= match.start() < stop for start, stop in spans):
                continue
            branches = _constexpr_branches(masked, match, region_end)
            if branches is None:
                continue
            condition, then_span, else_span = branches
            value = evaluate(*condition)
            if value is None:
                continue
            if not value:
                spans.append(then_span)
            elif else_span is not None:
                spans.append(else_span)
    return sorted(spans)


def _constexpr_branches(
    masked: str, match: "re.Match[str]", end: int
) -> Optional[Tuple[Span, Span, Optional[Span]]]:
    """Condition, first and second substatement of the ``if constexpr`` at ``match``, when all can be delimited."""
    open_paren = match.end() - 1
    condition_end = _matching(masked, open_paren, end, "(", ")")
    if condition_end < 0:
        return None
    then_start = _skip_space(masked, condition_end, end)
    then_end = _statement_end(masked, then_start, end)
    if then_end < 0:
        return None
    else_start, else_end = _else_branch(masked, then_end, end, 0)
    if else_end == -2:
        return None
    return (
        (open_paren + 1, condition_end - 1),
        (then_start, then_end),
        None if else_start < 0 else (else_start, else_end),
    )


def keep_chosen_constexpr_branches(
    code: str,
    masked: str,
    evaluate: Callable[[int, int], Optional[bool]],
) -> str:
    """``code`` with each decided ``if constexpr`` replaced by the substatement it keeps.

    ``evaluate`` is given positions of the original text: the statements are replaced from the last to the first, so
    the text in front of the one being decided is unchanged.
    """
    for match in reversed(list(_IF_CONSTEXPR_RE.finditer(masked))):
        branches = _constexpr_branches(masked, match, len(masked))
        if branches is None:
            continue
        condition, then_span, else_span = branches
        value = evaluate(*condition)
        if value is None:
            continue
        chosen = then_span if value else else_span
        start, end = match.start(), (else_span or then_span)[1]
        code, masked = (
            text[:start]
            + ("{}" if chosen is None else text[chosen[0] : chosen[1]])
            + text[end:]
            for text in (code, masked)
        )
    return code
