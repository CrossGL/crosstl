"""Give each declarator of a concrete struct type its own declaration.

``S a, b;`` declares ``a`` and ``b`` exactly as ``S a; S b;`` does: each
init-declarator is analyzed as if it were in a declaration by itself
([dcl.decl]/3), and each name's point of declaration follows its own complete
declarator ([basic.scope.pdecl]/1). Member-call lowering resolves a receiver
from the declaration that introduces it, so a struct-typed name after the
first declarator of a list would otherwise have no declaration of its own.

A type alias of a struct (``typedef S A;`` or ``using A = S;``) names the
same type, so ``A a, b;`` splits like ``S a, b;`` wherever the alias is in
scope.

Only simple-declarations that start a statement are split, and only when every
declarator is a plain (optionally pointer, reference or array) declarator with
an optional initializer. ``for`` init-statements, parameter lists and any list
that cannot be split exactly stay unchanged.
"""

import re
from bisect import bisect_right
from typing import Callable, Iterable, List, Optional, Sequence, Tuple

from .name_patterns import any_name

_SPECIFIER = (
    r"(?:const|volatile|thread|threadgroup|threadgroup_imageblock|device|"
    r"constant|static|constexpr)"
)
_TRAILING_SPECIFIERS = re.compile(rf"(?:\s+{_SPECIFIER}\b)*")
_DECLARATOR = re.compile(
    r"\s*(?:[*&]\s*(?:(?:const|volatile)\s+)*)*"
    r"[A-Za-z_]\w*\s*"
    r"(?:\[[^\[\]]*\]\s*)*"
    r"(?:(?:=|\{|\().*)?",
    re.DOTALL,
)
# The specifiers of a declaration, up to its first declarator.
_LIST_HEAD = re.compile(
    rf"\s*(?:{_SPECIFIER}\s+)*(?:(?:unsigned|signed)\s+)?[A-Za-z_][\w:]*"
    rf"(?:\s*<[^;=(){{}}]*>)?(?:\s+{_SPECIFIER}\b)*(?=\s*[*&]|\s+[A-Za-z_])"
)
_OPENERS = {"(": ")", "[": "]", "{": "}"}
_CLOSERS = {")", "]", "}"}
_DELIMITER = re.compile(r"[()\[\]{};]")


def _previous_significant_character(
    code: str,
    position: int,
    spans: Sequence[Tuple[int, int]],
    starts: Sequence[int],
) -> Optional[str]:
    """Return the nearest non-space character before ``position``.

    Comments and literals in ``spans`` (sorted, disjoint, starting at
    ``starts``) are skipped, so a
    comment line above a declaration does not hide the preceding ``;``.
    """
    index = position - 1
    while index >= 0:
        containing = bisect_right(starts, index) - 1
        if containing >= 0 and index < spans[containing][1]:
            index = spans[containing][0] - 1
        elif code[index].isspace():
            index -= 1
        else:
            return code[index]
    return None


def _statement_end(code: str, start: int) -> Optional[int]:
    """Return the offset of the top-level ``;`` that ends the statement."""
    stack: List[str] = []
    for match in _DELIMITER.finditer(code, start):
        character = match.group()
        if character in _OPENERS:
            stack.append(_OPENERS[character])
        elif character in _CLOSERS:
            if not stack or stack.pop() != character:
                return None
        elif character == ";" and not stack:
            return match.start()
    return None


def _top_level_declarators(text: str) -> List[str]:
    pieces: List[str] = []
    depth = 0
    piece_start = 0
    for index, character in enumerate(text):
        if character in _OPENERS:
            depth += 1
        elif character in _CLOSERS:
            depth -= 1
        elif character == "," and depth == 0:
            pieces.append(text[piece_start:index])
            piece_start = index + 1
    pieces.append(text[piece_start:])
    return pieces


_PLAIN_DECLARATOR = re.compile(r"\s*([A-Za-z_]\w*)\s*(?=[={(]|\Z)")


def plain_declarators_after(code: str, start: int) -> List[Tuple[int, str]]:
    """The ``(offset, name)`` of the later declarators of a declaration whose first name ends at ``start``.

    ``T a = v[i], b = v[j], *p, c[2];`` declares ``b`` with the type of ``a`` ([dcl.decl]/3). A pointer, reference or
    array declarator changes the type, so it is left out.
    """
    semicolon = code.find(";", start)
    if semicolon < 0 or code.find(",", start, semicolon) < 0:
        return []
    end = _statement_end(code, start)
    if end is None:
        return []
    names: List[Tuple[int, str]] = []
    offset = start
    for index, piece in enumerate(_top_level_declarators(code[start:end])):
        match = _PLAIN_DECLARATOR.match(piece) if index else None
        if match is not None:
            names.append((offset + match.start(1), match.group(1)))
        offset += len(piece) + 1
    return names


def declarator_statements(statement: str) -> List[str]:
    """``["T a = x", "T *b"]`` for the declaration ``T a = x, *b;``.

    A statement that is not a plain declarator list is returned unchanged as the only element.
    """
    return [text for _, text in positioned_declarators(statement)]


def positioned_declarators(statement: str) -> List[Tuple[int, str]]:
    """Pair each single declaration with its start offset in the source statement."""
    if "," not in statement:
        return [(0, statement)]
    head = _LIST_HEAD.match(statement)
    if head is None:
        return [(0, statement)]
    declarators = _top_level_declarators(statement[head.end() :].rstrip("; \t\r\n"))
    if len(declarators) < 2 or not all(
        _DECLARATOR.fullmatch(piece) for piece in declarators
    ):
        return [(0, statement)]
    result = []
    offset = head.end()
    specifiers = head.group().strip()
    for piece in declarators:
        # Keep the first declaration at its type, then start each later
        # declaration at its own declarator, past the comma and whitespace.
        start = offset + len(piece) - len(piece.lstrip()) if result else 0
        result.append((start, f"{specifiers} {piece.strip()}"))
        offset += len(piece) + 1
    return result


def _overlaps(start: int, end: int, spans: Sequence[Tuple[int, int]]) -> bool:
    return any(span_start < end and start < span_end for span_start, span_end in spans)


def split_struct_declarator_lists(
    code: str,
    struct_names: Iterable[str],
    ignored_spans: Sequence[Tuple[int, int]] = (),
    names_struct_at: Optional[Callable[[str, int], bool]] = None,
) -> str:
    """Split ``S a, b;`` into ``S a; S b;`` for each concrete struct ``S``.

    ``struct_names`` may include alias names. When ``names_struct_at`` is
    given, a list is split only if ``names_struct_at(name, offset)`` confirms
    that the type name at ``offset`` denotes a struct there.
    """
    names = sorted(set(struct_names), key=lambda name: (-len(name), name))
    if not names or "," not in code:
        return code
    pattern = re.compile(
        rf"(?<![\w:.>])(?:{_SPECIFIER}\s+)*" rf"(?P<type>{any_name(names)})\b"
    )
    spans = sorted(ignored_spans)
    starts = [start for start, _end in spans]
    replacements: List[Tuple[int, int, str]] = []
    last_end = 0
    for match in pattern.finditer(code):
        start = match.start()
        if start < last_end:
            continue
        if names_struct_at is not None and not names_struct_at(
            match.group("type"), match.start("type")
        ):
            continue
        if _previous_significant_character(code, start, spans, starts) not in (
            None,
            ";",
            "{",
            "}",
        ):
            continue
        specifier_end = _TRAILING_SPECIFIERS.match(code, match.end()).end()
        end = _statement_end(code, specifier_end)
        if end is None:
            continue
        declarators = _top_level_declarators(code[specifier_end:end])
        if len(declarators) < 2:
            continue
        if not declarators[0][:1].isspace() and declarators[0][:1] not in "*&":
            continue
        if not all(_DECLARATOR.fullmatch(piece) for piece in declarators):
            continue
        if _overlaps(start, end, spans):
            continue
        specifiers = code[start:specifier_end]
        replacement = "; ".join(
            f"{specifiers} {declarator.strip()}" for declarator in declarators
        )
        replacements.append((start, end, replacement))
        last_end = end
    if not replacements:
        return code
    pieces: List[str] = []
    cursor = 0
    for start, end, replacement in replacements:
        pieces.append(code[cursor:start])
        pieces.append(replacement)
        cursor = end
    pieces.append(code[cursor:])
    return "".join(pieces)
