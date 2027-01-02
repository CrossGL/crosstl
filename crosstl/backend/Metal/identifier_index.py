"""Where the identifiers of a Metal source text stand, found once per text.

Preprocessing asks many questions about the same text: which calls name a template, which names follow a type, which
functions a body mentions. Each used to read the text again, one character at a time. An :class:`IdentifierIndex` lists
the identifiers outside literals and comments in source order, so that a pass only looks at them.
"""

from __future__ import annotations

import re
from bisect import bisect_left, bisect_right
from functools import lru_cache
from itertools import accumulate

from .identifier_scan import SKIPPED_TEXT
from .source_analysis_cache import FRAGMENT_LENGTH_LIMIT

__all__ = [
    "IdentifierIndex",
    "called_identifiers",
    "identifier_index",
    "mentioned_identifiers",
]

# A scan of the characters starts an identifier at the first letter or underscore, even after a digit, as in ``0x1f``.
_CODE = re.compile(rf"{SKIPPED_TEXT}|([^\W\d]\w*)", re.DOTALL)
_CALL = re.compile(rf"{SKIPPED_TEXT}|(?P<name>[^\W\d]\w*)(?P<call>\s*\()?", re.DOTALL)


def _from_first_letter(name: str, start: int) -> tuple[str, int]:
    """``[^\\W\\d]`` also matches numerals such as ², which can continue an identifier but not start one."""
    while name and not (name[0].isalpha() or name[0] == "_"):
        name, start = name[1:], start + 1
    return name, start


class IdentifierIndex:
    """The identifiers of one text: ``names[k]`` starts at ``starts[k]``."""

    __slots__ = ("_places", "names", "starts")

    def __init__(self, code: str) -> None:
        # Keep only the spelling and offset of each match. Expanded templates
        # can contain hundreds of thousands of identifiers.
        starts: list[int] = []
        names: list[str] = []
        ascii_only = code.isascii()
        for match in _CODE.finditer(code):
            if not match.lastindex:
                continue
            start, name = match.start(), match.group()
            if not ascii_only:
                name, start = _from_first_letter(name, start)
                if not name:
                    continue
            starts.append(start)
            names.append(name)
        self.starts = starts
        self.names = names
        self._places: dict[str, list[int]] | None = None

    def places(self, names, start: int = 0, end: int | None = None):
        """``(start, name)`` of every identifier from ``start`` to ``end`` that is one of ``names``, in source order."""
        if self._places is None:
            self._places = {}
            for place, name in zip(self.starts, self.names):
                self._places.setdefault(name, []).append(place)
        found = []
        for name in set(names):
            places = self._places.get(name)
            if places is not None:
                first = bisect_left(places, start) if start else 0
                last = len(places) if end is None else bisect_left(places, end, first)
                found += [(place, name) for place in places[first:last]]
        found.sort()
        return found

    def outside_ranges(self, spans):
        """Prepare repeated subrange scans excluding the same declarations."""
        spans = sorted(spans)
        starts = [start for start, _ in spans]
        # Nested declarations need not end in order. A short inner span
        # must not hide an enclosing one that still covers the argument.
        ends = list(accumulate((end for _, end in spans), max))

        def within(start: int, end: int):
            first = bisect_right(ends, start)
            last = bisect_left(starts, end, first)
            return self.outside(spans[first:last], start, end)

        return within

    def outside(self, spans, start: int = 0, end: int | None = None):
        """Yield ``(start, name)`` of the identifiers from ``start`` to ``end`` that no span of ``spans`` holds."""
        starts, names = self.starts, self.names
        position = bisect_left(starts, start)
        stop = len(starts) if end is None else bisect_left(starts, end)
        for span_start, span_end in sorted(spans):
            if span_end <= span_start:
                continue
            if position >= stop:
                return
            before = min(stop, bisect_left(starts, span_start, position))
            for index in range(position, before):
                yield starts[index], names[index]
            position = max(position, bisect_left(starts, span_end, before))
        for index in range(position, stop):
            yield starts[index], names[index]


# A pass that changes nothing hands the same text to the next one. The many short texts must not drive out the long ones.
_index_of_source = lru_cache(maxsize=8)(IdentifierIndex)
_index_of_fragment = lru_cache(maxsize=256)(IdentifierIndex)


def identifier_index(code: str) -> IdentifierIndex:
    """The index of ``code``."""
    return (
        _index_of_fragment(code)
        if len(code) < FRAGMENT_LENGTH_LIMIT
        else _index_of_source(code)
    )


@lru_cache(maxsize=512)
def mentioned_identifiers(code: str) -> frozenset[str]:
    """The identifiers that ``code``, such as the text of one function, names."""
    names = frozenset(_CODE.findall(code))
    if not code.isascii():
        names = frozenset(_from_first_letter(name, 0)[0] for name in names)
    return names - {""}


@lru_cache(maxsize=1024)
def called_identifiers(code: str) -> tuple[tuple[str, int], ...]:
    """``(name, start)`` of every identifier in ``code`` that a parenthesis follows."""
    if "(" not in code:
        return ()
    calls = (
        _from_first_letter(match["name"], match.start())
        for match in _CALL.finditer(code)
        if match.lastgroup == "call"
    )
    return tuple(call for call in calls if call[0])
