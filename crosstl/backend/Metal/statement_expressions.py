"""Statement expressions, the blocks in parentheses that Clang and GCC take as expressions.

Metal's compiler is Clang, and macros use the form to evaluate their arguments once or to hold several statements::

    #define PUT(i, v)  ({ if (wide) { out[(i)] = v; } n++; })        PUT(n, 7);        if (wide) { out[(n)] = 7; } n++;
    #define MAX(a, b)  ({ uint x = (a); uint y = (b); x > y ? x : y; })

The value is the one of the last statement. :func:`write_statement_expressions` writes a block where the expression is a
whole statement, and a lambda that is called at once elsewhere, ``[&]() { uint x = ...; return x > y ? x : y; }()``.
A ``return``, ``break`` or ``continue`` that leaves the block means something else in a lambda, so the text stays then
and the parser refuses it.
"""

from __future__ import annotations

import re

from .text_scanners import mask_comments_and_literals

__all__ = ["write_statement_expressions"]

_OPENING = re.compile(r"\(\s*\{")
_WORD_BEFORE = re.compile(r"(\w+)\s*$")
# Words that may precede an expression. After any other name the parenthesis starts the arguments of a call.
_EXPRESSION_FOLLOWS = frozenset({"return", "else", "do", "case"})
_CONTROL = frozenset({"if", "constexpr", "while", "for", "switch"})
_STATEMENT = re.compile(r"\s*(?:if|else|for|while|do|switch)\b|\s*(?:\{|$)")
_BLOCK_ENDS = re.compile(r"\}\s*[^\s;,).]")
_LEAVES = re.compile(r"\b(?:return|break|continue|goto)\b")


def write_statement_expressions(code: str) -> str:
    """``code`` with its statement expressions as blocks and as lambdas that are called at once."""
    if not _OPENING.search(code):
        return code
    masked = mask_comments_and_literals(code)
    position = 0
    while (found := _OPENING.search(masked, position)) is not None:
        position = found.end()
        body = (found.end(), _closing_brace(masked, found.end()))
        end = re.compile(r"\}\s*\)").match(masked, body[1])
        if end is None or not re.search(r"[;}]\s*$", masked[slice(*body)]):
            continue
        before = masked[: found.start()].rstrip()
        word = _WORD_BEFORE.search(before)
        if before.endswith((">", "]")) or word and word[1] not in _EXPRESSION_FOLLOWS:
            continue
        text = _block(code, masked, before, body, end.end())
        if text is None:
            continue
        written, stop = text
        code = code[: found.start()] + written + code[stop:]
        masked = mask_comments_and_literals(code)
        position = found.start() + written.index("{") + 1
    return code


def _block(code, masked, before, body, end):
    """What replaces the statement expression with this ``body``, and where it ends, or ``None``."""
    after = re.compile(r"\s*;").match(masked, end)
    if after is not None and _starts_statement(before):
        return "{" + code[slice(*body)] + "}", after.end()
    inside = masked[slice(*body)]
    if _LEAVES.search(inside):
        return None
    last = _last_statement(inside)
    text = code[slice(*body)]
    if _STATEMENT.match(inside, last) is None:
        text = text[:last] + " return " + text[last:].lstrip()
    return "[&]() {" + text + "}()", end


def _starts_statement(before):
    """Whether a statement starts after the text ``before``."""
    if not before or before[-1] in ";{}" or re.search(r"\b(?:else|do)$", before):
        return True
    if not before.endswith(")"):
        return False
    depth = 0
    for position in range(len(before) - 1, -1, -1):
        depth += {")": 1, "(": -1}.get(before[position], 0)
        if depth == 0:
            word = _WORD_BEFORE.search(before, 0, position)
            return word is not None and word[1] in _CONTROL
    return False


def _last_statement(inside):
    """Where the last statement of a block starts."""
    starts, depth = [0], 0
    for position, character in enumerate(inside):
        depth += {"(": 1, "{": 1, "[": 1, ")": -1, "}": -1, "]": -1}.get(character, 0)
        if depth == 0 and (
            character == ";" or character == "}" and _BLOCK_ENDS.match(inside, position)
        ):
            starts.append(position + 1)
    return next(start for start in reversed(starts) if inside[start:].strip())


def _closing_brace(masked, start):
    """Where the block ends whose text starts at ``start``."""
    depth = 1
    for brace in re.compile(r"[{}]").finditer(masked, start):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            return brace.start()
    return len(masked)
