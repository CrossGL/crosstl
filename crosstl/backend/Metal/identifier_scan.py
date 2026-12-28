"""Find given names in Metal source text without visiting every character.

Preprocessing looks for a few names (the templates of a unit, the parameters of one template) in text that grows with
every materialized kernel. :func:`named_identifiers` lets the regular expression engine skip the rest: it yields the
occurrences of the names as whole identifiers outside string literals, character literals and comments.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .name_patterns import any_name

__all__ = ["named_identifiers", "reference_identifiers"]

_IDENTIFIER = re.compile(r"[^\W\d]\w*")
# A literal or comment that is not closed runs to the end of the text, except a line comment.
_SKIPPED = r""""(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|//[^\n]*|/\*(?:.*?\*/|.*)"""
_ANY_NAME = re.compile(rf"{_SKIPPED}|(?<!\w)(?P<name>[^\W\d]\w*)", re.DOTALL)
# Reachability starts reading at the first letter or underscore, even after a number.
_REFERENCE = re.compile(rf"{_SKIPPED}|(?P<name>[^\W\d]\w*)(?P<call>\s*\()?", re.DOTALL)
# Compiling a pattern for one set of names pays off only on a text longer than this.
_SHORT_TEXT = 2000


@lru_cache(maxsize=256)
def _name_pattern(names):
    alternatives = any_name(sorted(names))
    return re.compile(rf"{_SKIPPED}|(?<!\w)(?P<name>{alternatives})(?!\w)", re.DOTALL)


def named_identifiers(code, names, start=0):
    """Yield the matches of ``names`` from ``start`` on, in order; ``start`` is not inside a literal or comment."""
    if not any(name in code for name in names):
        return
    if len(code) - start < _SHORT_TEXT:
        for match in _ANY_NAME.finditer(code, start):
            if match.lastgroup is not None and match.group() in names:
                yield match
        return
    names = frozenset(name for name in names if _IDENTIFIER.fullmatch(name))
    if not names:
        return
    for match in _name_pattern(names).finditer(code, start):
        if match.lastgroup is not None:
            yield match


def reference_identifiers(code, names, *, calls_only=False):
    """Yield each referenced name and its start in source order, including repeated uses."""
    if not names or (calls_only and "(" not in code):
        return
    for match in _REFERENCE.finditer(code):
        if match.lastgroup is None or (calls_only and match.lastgroup != "call"):
            continue
        start = match.start()
        # [^\W\d] also accepts non-decimal numerals like ². They can continue
        # a Metal identifier, but the source scanner cannot start one there.
        end = match.end("name")
        while start < end and not (code[start].isalpha() or code[start] == "_"):
            start += 1
        if start < end:
            name = code[start:end]
            if name in names:
                yield name, start
