"""Find given names in Metal source text without visiting every character.

Preprocessing looks for a few names (the templates of a unit, the parameters of one template) in text that grows with
every materialized kernel. :func:`named_identifiers` lets the regular expression engine skip the rest: it yields the
occurrences of the names as whole identifiers outside string literals, character literals and comments.
"""

from __future__ import annotations

import re
from functools import lru_cache

from .name_patterns import identifier_branches

__all__ = [
    "LITERAL_TEXT",
    "SKIPPED_TEXT",
    "named_identifiers",
]

_IDENTIFIER = re.compile(r"[^\W\d]\w*")
# A literal or comment that is not closed runs to the end of the text, except a line comment.
LITERAL_TEXT = r""""[^"\\]*(?:\\.?[^"\\]*)*"?|'[^'\\]*(?:\\.?[^'\\]*)*'?"""
SKIPPED_TEXT = LITERAL_TEXT + r"|//[^\n]*|/\*(?:.*?\*/|.*)"
_ANY_NAME = re.compile(rf"{SKIPPED_TEXT}|(?<!\w)(?P<name>[^\W\d]\w*)", re.DOTALL)
# Compiling a pattern for one set of names pays off only on a text longer than this.
_SHORT_TEXT = 2000


@lru_cache(maxsize=256)
def _name_pattern(names):
    alternatives = identifier_branches(sorted(names))
    return re.compile(rf"(?P<name>{SKIPPED_TEXT}|{alternatives})", re.DOTALL)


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
        # One capture around the alternatives leaves each branch's
        # initial exposed. Literals and comments always begin with punctuation.
        if code[match.start()] not in "\"'/":
            yield match
