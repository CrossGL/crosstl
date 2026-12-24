"""The declaration statements of a Metal function that are in scope where a call stands.

Project materialization types the arguments of a call from the declarations before it. This module finds the text of
those declarations without parsing the function: the statements of the blocks around the call, and the first clause
of each ``for``, ``if`` or ``switch`` whose statement holds the call, as in ``for (int i = 0; i < n; ++i) f(i);``.
"""

from __future__ import annotations

import re
from typing import Any, NamedTuple, Sequence

from crosstl.backend.Metal.text_scanners import strip_comments_outside_strings
from crosstl.project.metal_source_scans import (
    next_statement_scan_stop,
    read_metal_string,
)

__all__ = [
    "DeclarationScan",
    "declaration_scan",
    "scoped_statement_spans",
    "statement_spans",
]


_CONTROL_RE = re.compile(r"(?<![\w.])(?:for|if|switch|while)\s*(?:constexpr\s*)?\Z")
_CONTROL_START_RE = re.compile(r"(?:for|if|switch|while)\s*(?:constexpr\s*)?\(")
_ELSE_RE = re.compile(r"else\b")
_BLOCK_PREFIX_RE = re.compile(
    r"^(?:(?:_Pragma\s*\(\s*\"(?:\\.|[^\"\\])*\"\s*\)|\[\[[^\]]*\]\])\s*)*"
    r"(?:if|else|for|while|switch|case|default|do|try|catch|struct|class|union|enum)\b"
)
_LAMBDA_PREFIX_RE = re.compile(
    r"(?:^|[=,(])\s*\[[^\]\n]*\](?:\s*\([^{};]*\))?"
    r"(?:\s*(?:mutable|constexpr|consteval|noexcept))*\s*$"
)


class DeclarationScan(NamedTuple):
    statements: list[tuple[int, int]]  # Each statement that a `;` ends, in any block.
    outer: list[tuple[int, int]]  # Those of the scanned block itself.
    clauses: list[tuple[int, int, int]]  # A first clause, and the end of its scope.

    def clauses_at(self, position: int) -> list[tuple[int, int]]:
        """The first clauses whose names are in scope at ``position``."""
        return [
            (start, end)
            for start, end, scope_end in self.clauses
            if end <= position < scope_end
        ]


def _at_line_start(source: str, position: int) -> bool:
    line_start = source.rfind("\n", 0, position) + 1
    return not source[line_start:position].strip()


def _statement_start(source: str, start: int, end: int) -> int:
    """Return where the statement in ``source[start:end]`` begins.

    A statement span runs from the previous ``;``, so it can begin with the
    trailing comment of the line before (``int n = 8; // size``).  Comments are
    not part of the statement ([lex.comment]), so skip them and whitespace, and
    so is a preserved directive line such as ``#pragma clang loop``, which ends
    without a semicolon.
    """
    position = start
    while position < end:
        if source[position].isspace():
            position += 1
        elif source[position] == "#" and _at_line_start(source, position):
            line_end = source.find("\n", position, end)
            position = end if line_end == -1 else line_end + 1
        else:
            following = _after_comment(source, position, end)
            if following is None:
                return position
            position = following
    return start


def _after_comment(source: str, position: int, stop: int) -> int | None:
    """The end of the comment at ``position``, or None when there is none."""
    if source.startswith("//", position):
        line_end = source.find("\n", position, stop)
        return stop if line_end == -1 else line_end + 1
    if source.startswith("/*", position):
        comment_end = source.find("*/", position + 2, stop)
        return stop if comment_end == -1 else comment_end + 2
    return None


def _next_delimiter(source: str, position: int, stop: int) -> int:
    """The first delimiter or ``;`` from ``position`` on that is not in a comment or a literal."""
    while position < stop:
        position = next_statement_scan_stop(source, position, stop)
        if position >= stop:
            return stop
        if source[position] in "\"'":
            position += read_metal_string(source, position)[1]
            continue
        following = _after_comment(source, position, stop)
        if following is not None:
            position = following
            continue
        if source[position] in ";()[]{}":
            return position
        position += 1
    return stop


def _balanced_end(source: str, opening: int, stop: int) -> int:
    """The position after the delimiter that closes the one at ``opening``."""
    depth = 0
    position = opening
    while position < stop:
        position = _next_delimiter(source, position, stop)
        if position >= stop:
            break
        if source[position] in "([{":
            depth += 1
        elif source[position] in ")]}":
            depth -= 1
            if depth == 0:
                return position + 1
        position += 1
    return stop


def _controlled_end(source: str, position: int, stop: int) -> int:
    """The end of the statement at ``position``, which a ``for``, ``if`` or ``switch`` controls."""
    position = _statement_start(source, position, stop)
    nested = _CONTROL_START_RE.match(source, position, stop)
    if nested is not None:
        end = _controlled_end(
            source, _balanced_end(source, nested.end() - 1, stop), stop
        )
    elif source.startswith("{", position):
        end = _balanced_end(source, position, stop)
    else:
        end = position
        while end < stop:
            end = _next_delimiter(source, end, stop)
            if end >= stop:
                break
            if source[end] == ";":
                end += 1
                break
            end = _balanced_end(source, end, stop) if source[end] in "([{" else end + 1
    following = _statement_start(source, end, stop)
    alternative = _ELSE_RE.match(source, following, stop)
    if alternative is not None:
        return _controlled_end(source, alternative.end(), stop)
    return end


def _opens_block(prefix: str) -> bool:
    """Whether a ``{`` after ``prefix`` opens a statement block rather than a braced initializer."""
    return (
        not prefix
        or _BLOCK_PREFIX_RE.match(prefix) is not None
        or _LAMBDA_PREFIX_RE.search(prefix) is not None
    )


def _scan(source: str, start: int, stop: int) -> DeclarationScan:
    scan = DeclarationScan([], [], [])
    statement_start = start
    depth = 0
    clause_start: int | None = None
    blocks: list[bool] = []
    position = start
    while True:
        position = _next_delimiter(source, position, stop)
        if position >= stop:
            return scan
        character = source[position]
        if character == ";" and depth == 0:
            span = (
                _statement_start(source, statement_start, position + 1),
                position + 1,
            )
            scan.statements.append(span)
            if not blocks:
                scan.outer.append(span)
            statement_start = position + 1
        elif character == ";" and depth == 1 and clause_start is not None:
            header_end = _balanced_end(source, clause_start - 1, stop)
            scan.clauses.append(
                (
                    _statement_start(source, clause_start, position + 1),
                    position + 1,
                    _controlled_end(source, header_end, stop),
                )
            )
            clause_start = None
        elif character in "([":
            if depth == 0:
                word = source[max(statement_start, position - 40) : position]
                control = character == "(" and _CONTROL_RE.search(word) is not None
                clause_start = position + 1 if control else None
            depth += 1
        elif character in ")]":
            depth = max(0, depth - 1)
        elif character == "{" and depth == 0:
            # A comment before a nested block is not a statement prefix, and neither is a preserved directive line
            # that precedes it. Only statement blocks start a new statement.
            opens_block = _opens_block(
                strip_comments_outside_strings(
                    source[
                        _statement_start(source, statement_start, position) : position
                    ],
                    read_metal_string,
                ).strip()
            )
            blocks.append(opens_block)
            if opens_block:
                statement_start = position + 1
        elif character == "}" and depth == 0:
            if not blocks or blocks.pop():
                statement_start = position + 1
        position += 1


def declaration_scan(
    source: str,
    start: int,
    end: int,
    scans: dict[tuple[int, int], DeclarationScan] | None = None,
) -> DeclarationScan:
    """The scan of ``source[start:end]``, a function body. ``scans`` keeps it for the other calls in the function."""
    if scans is None:
        return _scan(source, start, end)
    known = scans.get((start, end))
    if known is None:
        known = scans[(start, end)] = _scan(source, start, end)
    return known


def statement_spans(source: str, start: int, end: int) -> list[tuple[int, int]]:
    """The statements of the block ``source[start:end]`` that a ``;`` ends, without those of the blocks in it."""
    return declaration_scan(source, start, end).outer


def scoped_statement_spans(
    preprocessor: Any,
    source: str,
    start: int,
    end: int,
    position: int,
    lexical_scopes: Sequence[tuple[int, int]] | None = None,
    scans: dict[tuple[int, int], DeclarationScan] | None = None,
) -> list[tuple[int, int]]:
    """The statements and first clauses of ``source[start:end]`` whose declarations are in scope at ``position``."""
    if lexical_scopes is None:
        lexical_scopes = preprocessor._find_lexical_brace_scopes(source)
    scan = declaration_scan(source, start, end, scans)
    active_scopes = {
        scope for scope in lexical_scopes if scope[0] <= position < scope[1]
    }
    spans = [
        span
        for span in scan.statements
        if span[1] <= position
        and preprocessor._innermost_lexical_scope(lexical_scopes, span[0], len(source))
        in active_scopes
    ]
    return sorted([*spans, *scan.clauses_at(position)])
