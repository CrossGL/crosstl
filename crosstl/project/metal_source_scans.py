"""Skip-ahead helpers for the character scans of Metal project materialization.

The materialization passes in :mod:`crosstl.project.pipeline` walk Metal source text one character at a time, and
most characters only advance the scan. These helpers find the next character at which a scan can act, so that the
scan jumps over the others and reaches the same positions with the same state, only sooner.

A stop pattern may match more characters than a scan acts on. The scan re-examines the character it lands on, so a
superset changes nothing; a pattern that missed a character the scan acts on would change the result.
"""

from __future__ import annotations

import re
from collections.abc import Container

__all__ = [
    "next_identifier_scan_stop",
    "next_statement_scan_stop",
    "qualified_type_uses",
    "read_metal_string",
]

# An identifier scan acts on a quote that opens a literal, a slash that may open a comment, and a character that may
# begin an identifier. ``[^\W\d]`` matches the underscore and every character ``str.isalpha`` accepts, because
# ``\w`` covers ``str.isalnum`` and no alphabetic character is a decimal digit.
_IDENTIFIER_SCAN_STOP = re.compile(r"[\"'/]|[^\W\d]")

# A statement scan also acts on the delimiters whose depth it tracks and on the semicolon that ends a statement.
_STATEMENT_SCAN_STOP = re.compile(r"[\"'/;()\[\]<>{}]")


def next_identifier_scan_stop(source: str, start: int, end: int) -> int:
    """The first position in ``source[start:end]`` an identifier scan acts on, or ``end``."""
    match = _IDENTIFIER_SCAN_STOP.search(source, start, end)
    return end if match is None else match.start()


def next_statement_scan_stop(source: str, start: int, end: int) -> int:
    """The first position in ``source[start:end]`` a statement scan acts on, or ``end``."""
    match = _STATEMENT_SCAN_STOP.search(source, start, end)
    return end if match is None else match.start()


def read_metal_string(source: str, start: int) -> tuple[str, int]:
    """The quoted literal at ``start`` and its length."""
    quote = source[start]
    i = start + 1
    while i < len(source):
        if source[i] == "\\":
            i += 2
            continue
        if source[i] == quote:
            return source[start : i + 1], i + 1 - start
        i += 1
    return source[start:], len(source) - start


# Leave the member available as the next owner in e.g. "ns:: Tile::Element".
# Taking the span of the capture includes the member in the replacement.
_QUALIFIED_TYPE = re.compile(
    r"(?<![A-Za-z0-9_:])(?:typename\s+)?([^\W\d]\w*)\s*::\s*(?=([^\W\d]\w*)\b)"
)


def qualified_type_uses(
    masked_source: str, owners: Container[str]
) -> dict[tuple[str, str], list[tuple[int, int]]]:
    """Index qualified names once for all materialized owners in this source."""

    uses: dict[tuple[str, str], list[tuple[int, int]]] = {}
    for match in _QUALIFIED_TYPE.finditer(masked_source):
        if match[1] not in owners:
            continue
        spans = uses.setdefault((match[1], match[2]), [])
        # Each pair has its own non-overlapping matches, as when scanning
        # separately. In "A :: A :: A" the middle token is already consumed.
        if not spans or spans[-1][1] <= match.start():
            spans.append((match.start(), match.end(2)))
    return uses
