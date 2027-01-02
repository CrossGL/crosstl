"""Peak memory and identifier offsets in an expanded Metal source."""

import gc
import weakref
from types import SimpleNamespace

from crosstl.backend.Metal import identifier_index


def test_index_releases_matches_during_the_scan(monkeypatch):
    pattern = identifier_index._CODE

    class TrackedMatch:
        # A regular re.Match does not support weak references.
        def __init__(self, match):
            self.lastindex = match.lastindex
            self.start = match.start
            self.group = match.group

    def matches(code):
        hits = pattern.finditer(code)
        first = TrackedMatch(next(hits))
        previous = weakref.ref(first)
        yield first
        del first
        yield from hits
        gc.collect()
        assert previous() is None

    monkeypatch.setattr(identifier_index, "_CODE", SimpleNamespace(finditer=matches))
    index = identifier_index.IdentifierIndex("box.value; " * 256)
    assert index.names == ["box", "value"] * 256
    assert index.starts[-2:] == [255 * 11, 255 * 11 + 4]


def test_unicode_prefixes_keep_offsets_after_skipped_text():
    code = (
        r'"hidden \"name" /* skip::type */ ns::Box<²²élève>::read(², 0x1f);'
        "\n// skip::member\n"
        "ø::tail"
    )
    names = ["ns", "Box", "élève", "read", "x1f", "ø", "tail"]
    expected = [(code.index(name), name) for name in names]
    index = identifier_index.IdentifierIndex(code)
    assert list(zip(index.starts, index.names)) == expected
    assert index.places(names, code.index("élève"), code.index("ø")) == expected[2:5]
