"""The data the sources (:mod:`.sources`) and the planner (:mod:`.engine`) exchange."""

from __future__ import annotations

import base64
import re
import zlib
from collections.abc import Iterable
from dataclasses import dataclass, field
from urllib.parse import quote, unquote

LABEL = "automated"
MARKER = "<!-- crosstl-tracker key={} -->"
ITEMS = "<!-- crosstl-tracker items={} -->"
_MARKER = re.compile(r"<!-- crosstl-(?:tracker|coverage) key=([^\s>]+) -->")
_ITEMS = re.compile(r"<!-- crosstl-tracker items=(\S*) -->")
# A large native checker outage can cover thousands of cells in one issue. A colon in
# an ordinary item is percent-escaped, so this prefix cannot be a legacy item name.
_PACKED = "z1:"
_MAX_UNPACKED = 4 * 1024 * 1024
_UNSAFE = re.compile(r"[^\w.:+-]")

# People change these after an issue is filed, so they are set when it is created and never put back.
TRIAGE = ("priority:", "effort:")
INVITATIONS = ("good first issue", "help wanted")
# An issue with this label describes something a target cannot do. Once closed it stays closed.
LIMITATION = "limitation"


@dataclass(frozen=True)
class Issue:
    number: int
    key: str
    state: str
    title: str
    body: str
    labels: tuple[str, ...] = ()
    # ``completed``, ``not_planned``, ``duplicate`` or ``""`` for an open issue.
    reason: str = ""
    # The database id, which the sub-issue calls take.
    id: int = 0
    milestone: str = ""
    # Whether the issue is a sub-issue, and how many it has.
    has_parent: bool = False
    children: int = 0
    # Only unclaimed reports filed by the workflow can be folded into a grouped report.
    unclaimed: bool = False


@dataclass(frozen=True)
class Finding:
    """One thing that should have an open issue.

    ``file`` is False for a gap that is too small for an issue of its own: an issue it already has is kept, but none
    is created, and the tracking issue lists it instead.
    """

    key: str
    title: str
    body: str
    labels: tuple[str, ...]
    parent: str = ""
    # Resolve these inline issue keys to existing reports when the planner has their numbers.
    references: tuple[str, ...] = field(default=(), kw_only=True)
    milestone: str = ""
    weight: int = 1
    file: bool = True
    # Epics and tracking issues are not counted against a run's limit of new issues.
    structural: bool = False
    # The translator or a measured output failed a direct check. A failing job alone is insufficient.
    direct_evidence: bool = field(default=False, kw_only=True)
    # A corroborated failure can sort first among equal findings of its own workflow.
    order_prefix: str = field(default="", kw_only=True)
    # Optional display names for earlier items. The planner still matches their original markers.
    pending_names: tuple[tuple[str, str], ...] = field(
        default=(), kw_only=True, compare=False
    )
    # Exact reports of individual jobs that failed again in this group, including the same step.
    previous: tuple[Finding, ...] = ()
    # An older key shared by unrelated failures can still identify this exact cell.
    previous_cell_key: str = field(default="", kw_only=True)
    # If these paths changed, earlier coverage can still establish the independent part of a group.
    recheck_after: tuple[str, ...] = ()
    independent: Finding | None = None


@dataclass(frozen=True)
class Scan:
    """What one source measured.

    ``owned`` holds the keys the source decided about this time, or prefixes of keys that end in ``/``. An open issue
    with such a key that no finding claims is closed with ``fixed`` as the comment. ``unmeasured`` names items without
    a result in this run. A source that cannot know all the missing items can instead give ``observed``, the items
    it did measure. A missing result can neither close an issue nor remove an item from it.
    """

    name: str
    findings: list[Finding]
    owned: tuple[str, ...] = ()
    fixed: str = "This no longer happens, so the issue is closed."
    unmeasured: frozenset[str] = field(default_factory=frozenset)
    # The commit that was measured. An issue closed by a later fix is not reopened by an older measurement.
    commit: str = ""
    observed: frozenset[str] | None = None
    # Historical failures may identify new work, but never decide the state of an existing report.
    create_only: bool = False
    # A verified descendant of the historical measurement, when checked against a checkout.
    historical_checkout: str = field(default="", kw_only=True)

    def findings_for(self, managed: dict[str, Issue]) -> list[Finding]:
        """Choose reports after the planner has resolved existing issue keys."""
        return self.findings

    def owns(self, key: str) -> bool:
        return not self.create_only and any(
            key == name or (name.endswith("/") and key.startswith(name))
            for name in self.owned
        )

    def pending(self, items: frozenset[str]) -> frozenset[str]:
        """The items from an earlier run that this scan cannot decide about."""
        missing = items & self.unmeasured
        if self.observed is not None:
            missing |= items - self.observed
        return missing


@dataclass(frozen=True)
class Action:
    kind: str
    key: str
    number: int | None = None
    title: str = ""
    body: str = ""
    labels: tuple[str, ...] = ()
    milestone: str = ""
    comment: str = ""
    reason: str = ""
    # For ``link``: the key of the parent issue.
    parent: str = ""
    # Recheck the individual issue before changing its key or closing it as a duplicate.
    original: Issue | None = None
    # Number to read the representative by and database ID to send in the duplicate close.
    duplicate_of: tuple[int, int] | None = None

    def describe(self) -> str:
        target = f"#{self.number}" if self.number else "new"
        if self.kind == "link":
            return f"{'link':<9} {target:<7} under {self.parent}"
        extra = f" ({self.reason})" if self.reason else ""
        return f"{self.kind:<9} {target:<7} {self.title or self.key}{extra}"


def make_key(*parts: str) -> str:
    return "/".join(_UNSAFE.sub("_", part) for part in parts)


def key_of(body: str | None) -> str:
    """The key in an issue body's marker, this package's or the coverage workflow's; ``""`` for any other issue."""
    found = _MARKER.search(body or "")
    return found.group(1) if found else ""


def items_marker(items: Iterable[str]) -> str:
    """Keep small reports readable and retain exact item identities through large partial runs."""
    names = ",".join(quote(item, safe="/.") for item in sorted(set(items)))
    if 24_000 < len(names) <= _MAX_UNPACKED and names.count(",") <= 65_535:
        packed = base64.b64encode(zlib.compress(names.encode("ascii"), 9)).decode(
            "ascii"
        )
        if len(packed) + len(_PACKED) < len(names):
            names = _PACKED + packed
    return ITEMS.format(names)


def items_of(body: str | None) -> frozenset[str]:
    found = _ITEMS.search(body or "")
    if not found or not found.group(1):
        return frozenset()
    names = found.group(1)
    if names.startswith(_PACKED):
        # Issue bodies are editable. Never inflate unbounded input or treat a damaged marker as an empty set.
        decoder = zlib.decompressobj()
        try:
            data = base64.b64decode(names[len(_PACKED) :], validate=True)
            raw = decoder.decompress(data, _MAX_UNPACKED + 1)
            if (
                not decoder.eof
                or decoder.unused_data
                or len(raw) > _MAX_UNPACKED
                or raw.count(b",") > 65_535
            ):
                raise ValueError("Invalid compressed issue items")
            names = raw.decode("ascii")
        except zlib.error as error:
            raise ValueError("Invalid compressed issue items") from error
    return frozenset(unquote(name) for name in names.split(","))
