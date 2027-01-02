"""The declarations visible at a position of a function's text.

:func:`visible_declarations` reads the parameters of a function and the variables, type aliases, structures and
enumerations its body declares, each with the block it is declared in ([basic.scope.block]). A variable a ``for``,
``if``, ``while`` or ``switch`` header declares ends with the statement the header controls, and a parameter of a lambda
with the lambda's body.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import lru_cache

__all__ = [
    "ScopeDeclaration",
    "matching_close",
    "split_arguments",
    "visible_declarations",
]

_CLOSING = {"(": ")", "[": "]", "{": "}"}
_KEYWORDS = frozenset(
    "break case continue default delete do else for goto if namespace new return sizeof switch template using "
    "typedef while".split()
)
_QUALIFIER = r"(?:const|constexpr|static|thread|device|constant|threadgroup|volatile)\b"
_ANGLES = r"<(?:[^<>;{}]|<(?:[^<>;{}]|<[^<>;{}]*>)*>)*>"
_DECLARATION = re.compile(
    rf"\s*(?:\[\[[^\[\]]*\]\]\s*)*(?P<type>(?:{_QUALIFIER}\s*)*(?:(?:typename|struct|unsigned|signed)\s+)?"
    rf"(?:::\s*)?[A-Za-z_]\w*(?:\s*{_ANGLES})?(?:\s*::\s*[A-Za-z_]\w*(?:\s*{_ANGLES})?)*(?:\s+{_QUALIFIER})*)"
    r"(?P<pointer>(?:\s*[*&]\s*(?:const\b|thread\b)?)*)\s*"
    r"(?:(?P<name>\b[A-Za-z_]\w*)|\(\s*(?P<reference>&)\s*(?P<referenced>[A-Za-z_]\w*)\s*\))\s*"
    r"(?P<extents>(?:\[(?!\[)[^\[\]]*\]\s*)*)(?=[=;,({:)\[]|\Z)"
)
_DEFINITION = re.compile(
    r"\s*(?:using\s+(?P<alias>[A-Za-z_]\w*)\s*=|(?:struct|class|union|enum(?:\s+class)?)\s+(?P<type>[A-Za-z_]\w*)"
    r"\s*(?::[^{;]*)?\{|typedef\b[^;]*?\b(?P<typedef>[A-Za-z_]\w*)\s*(?=;))"
)


@dataclass(frozen=True)
class ScopeDeclaration:
    """One declared name: ``type_text``, ``pointer`` and ``extents`` are the parts of its declaration.

    ``position`` and ``end`` delimit the declaration statement, and ``depth`` counts the blocks around it.
    For a later declarator of that statement, ``visible_from`` records its own start.
    """

    name: str
    type_text: str
    pointer: str
    extents: str
    position: int
    end: int
    depth: int
    kind: str = "variable"
    visible_from: int = 0


def matching_close(masked: str, opening: int) -> int | None:
    """The position of the bracket that closes the one at ``opening``, in text without comments and literals."""
    opened, closed = masked[opening], _CLOSING[masked[opening]]
    depth = 0
    for match in re.compile(rf"[{re.escape(opened + closed)}]").finditer(
        masked, opening
    ):
        depth += 1 if match.group() == opened else -1
        if not depth:
            return match.start()
    return None


def split_arguments(
    text: str, masked: str | None = None, opening: int = -1, closing: int | None = None
) -> list[str]:
    """The top-level comma-separated parts of ``text`` between ``opening`` and ``closing``."""
    masked = text if masked is None else masked
    closing = len(text) if closing is None else closing
    parts = []
    start = opening + 1
    depth = 0
    angles = 0
    for index in range(start, closing):
        character = masked[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            depth -= 1
        elif character == "<" and _opens_template_list(masked, index, closing):
            angles += 1
        elif character == ">" and angles and masked[index - 1] != "-":
            angles -= 1
        elif character == "," and not depth and not angles:
            parts.append(text[start:index].strip())
            start = index + 1
    last = text[start:closing].strip()
    return [*parts, last] if parts or last else []


def _opens_template_list(masked: str, index: int, closing: int) -> bool:
    return (
        re.compile(rf"{_ANGLES}\s*[({{:&*,>\w]|{_ANGLES}\s*\Z").match(
            masked, index, closing
        )
        is not None
    )


def _controlled_end(masked: str, closing: int) -> int:
    """The end of the statement that follows the header closed at ``closing``."""
    position = closing + 1
    while True:
        following = re.compile(r"\s*(?:(?:constexpr|else)\b\s*)*").match(
            masked, position
        )
        position = following.end()
        if position >= len(masked):
            return len(masked)
        if masked[position] == "{":
            return matching_close(masked, position) or len(masked)
        header = re.compile(r"(?:for|if|while|switch)\s*(?:constexpr\s*)?\(").match(
            masked, position
        )
        if header is None:
            break
        position = (matching_close(masked, header.end() - 1) or len(masked)) + 1
    depth = 0
    for index in range(position, len(masked)):
        if masked[index] in "([{":
            depth += 1
        elif masked[index] in ")]}":
            depth -= 1
        if depth < 0 or (masked[index] == ";" and not depth):
            return index
    return len(masked)


def _statement_end(masked: str, position: int) -> int:
    depth = 0
    for index in range(position, len(masked)):
        character = masked[index]
        if character in "([{":
            depth += 1
        elif character in ")]}":
            if not depth:
                return index
            depth -= 1
        elif character == ";" and not depth:
            return index + 1
    return len(masked)


def _declared(masked: str, start: int, depth: int, single: bool):
    """The declarations of the statement (or the ``single`` parameter) at ``start``."""
    definition = None if single else _DEFINITION.match(masked, start)
    if definition is not None:
        name = definition["alias"] or definition["type"] or definition["typedef"]
        end = _statement_end(masked, definition.start())
        return [
            ScopeDeclaration(name, "", "", "", start, end, depth, "definition"),
        ]
    match = _DECLARATION.match(masked, start)
    if match is None:
        return []
    # A global type such as ::math::Vector starts with a scope operator.
    first = re.match(r"[A-Za-z_]\w*", match["type"])
    if first and first.group() in _KEYWORDS:
        return []
    if (
        match["type"].split()[-1] in {"const", "constexpr", "static"}
        and not match["pointer"]
    ):
        return []
    end = match.end() if single else _statement_end(masked, start)
    type_text = " ".join(match["type"].split())
    found = [
        ScopeDeclaration(
            match["name"] or match["referenced"],
            type_text,
            match["pointer"].strip() or (match["reference"] or ""),
            match["extents"].strip(),
            start,
            end,
            depth,
        )
    ]
    if not single and masked.find(",", match.end(), end) != -1:
        # In "int a = f(x), x = 1" the first initializer still sees the outer x.
        parts = split_arguments(masked, None, match.end() - 1, end)
        cursor = match.end()
        for index, declarator in enumerate(parts):
            offset = masked.index(declarator, cursor, end)
            cursor = offset + len(declarator)
            if index == 0:
                continue
            named = re.match(
                r"\s*(?P<pointer>[*&]*)\s*(?P<name>[A-Za-z_]\w*)\s*(?P<extents>(?:\[[^\[\]]*\]\s*)*)",
                declarator,
            )
            if named:
                found.append(
                    ScopeDeclaration(
                        named["name"],
                        type_text,
                        named["pointer"],
                        named["extents"].strip(),
                        start,
                        end,
                        depth,
                        visible_from=offset,
                    )
                )
    return found


def _parameters(masked: str, opening: int, closing: int, depth: int):
    found = []
    position = opening + 1
    for part in split_arguments(masked, None, opening, closing):
        start = masked.index(part, position) if part else position
        found += _declared(masked[:closing], start, depth, True)
        position = start + len(part)
    return found


_CONTROL_KEYWORD = re.compile(r"\b(?:for|if|while|switch)\Z")


def _before_space(text: str, end: int) -> int:
    while end and text[end - 1].isspace():
        end -= 1
    return end


def _control_header(masked: str, end: int) -> bool:
    """Match only the word before the parenthesis, skipping an optional constexpr."""
    if masked.endswith("constexpr", 0, end):
        start = end - len("constexpr")
        if not start or not masked[start - 1].isspace():
            return False
        end = _before_space(masked, start)
    return _CONTROL_KEYWORD.search(masked, max(0, end - len("switch")), end) is not None


@lru_cache(maxsize=16)
def _scoped_declarations(masked: str, body_start: int):
    """``(declaration, scope end)`` of every declaration of the function, in source order."""
    found = []
    if body_start:
        header = masked[: body_start - 1].rstrip()
        closing = header.rfind(")")
        opening = closing
        depth = 0
        while opening >= 0:
            depth += {")": 1, "(": -1}.get(masked[opening], 0)
            if not depth:
                break
            opening -= 1
        if opening >= 0:
            found += [
                (declaration, len(masked))
                for declaration in _parameters(masked, opening, closing, 0)
            ]
    scopes = [len(masked)]
    found += [
        (declaration, len(masked))
        for declaration in _declared(masked, body_start, 0, False)
    ]
    starts = []
    for match in re.compile(r"[{};(]").finditer(masked, body_start):
        character = match.group()
        position = match.start()
        if character == "{":
            scopes.append(matching_close(masked, position) or len(masked))
            starts.append(position + 1)
        elif character == "}":
            if len(scopes) > 1:
                scopes.pop()
            starts.append(position + 1)
        elif character == ";":
            starts.append(position + 1)
        else:
            # Most parentheses are ordinary calls. They introduce no
            # declarations, so leave their arguments to the outer scan.
            end = _before_space(masked, position)
            capture = masked.endswith("]", 0, end)
            if not capture and not _control_header(masked, end):
                continue
            closing = matching_close(masked, position)
            if closing is None:
                continue
            if not capture:
                end = _controlled_end(masked, closing)
                found += [
                    (declaration, end)
                    for declaration in _declared(
                        masked[:closing], position + 1, len(scopes), False
                    )
                ]
            else:
                body = re.compile(r"[^{};()]*\{").match(masked, closing + 1)
                if body is not None:
                    end = matching_close(masked, body.end() - 1) or len(masked)
                    found += [
                        (declaration, end)
                        for declaration in _parameters(
                            masked, position, closing, len(scopes)
                        )
                    ]
        for start in starts:
            found += [
                (declaration, scopes[-1])
                for declaration in _declared(masked, start, len(scopes) - 1, False)
            ]
        starts = []
    return tuple(sorted(found, key=lambda entry: entry[0].position))


def visible_declarations(
    masked: str, body_start: int, position: int
) -> dict[str, ScopeDeclaration]:
    """The declaration each name has at ``position`` of a function whose body starts at ``body_start``.

    ``masked`` is the text of the function without comments and literals; with ``body_start`` 0 it is a body alone.
    """
    return {
        declaration.name: declaration
        for declaration, end in _scoped_declarations(masked, body_start)
        if declaration.visible_from <= position
        if declaration.position < position < end or (position == len(masked) == end)
    }
