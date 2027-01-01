"""Position-sensitive scanning of Metal library arrays."""

import pytest

from crosstl.backend.Metal import library_arrays
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


def _declarations(source, aggregates=()):
    calls = []

    def resolve(name, position):
        calls.append((name, position))
        return "uint" if name == "Element" else name

    rows = library_arrays.library_array_declarations(
        MetalPreprocessor(), source, aggregates, resolve
    )
    return list(rows), calls


@pytest.mark.parametrize(
    "tail",
    [
        "",
        " int array[4];",
        " int myarray = 1;",
        " if (array < 4) {}",
        " other::array<Element, 4> notMetal;",
        " array",
        " array <",
    ],
)
def test_last_qualified_array_keeps_the_original_offset_and_alias_lookup(tail):
    source = (
        "array<Element, 3> first;\n"
        "::metal :: array\t\u2003\n <Element, 4> const &last;"
    ) + tail
    last = source.index("::metal")
    assert _declarations(source) == (
        [("first", "uint", 0), ("last", "uint", last)],
        [("Element", 0), ("Element", last)],
    )


def test_nested_array_and_user_type_named_array():
    source = "metal::array<array<int, 2>, 3> grid;"
    assert _declarations(source) == (
        [("grid", "array<int, 2>", 0)],
        [("int", 0)],
    )
    assert _declarations(source, {"array"}) == ([], [])


def test_array_scanner_does_not_search_the_kernel_after_the_last_head(monkeypatch):
    searched = []
    pattern = library_arrays._ARRAY

    class Scan:
        match = pattern.match

        def finditer(self, source, start=0, end=None):
            if end is None:
                end = len(source)
            searched.append(end)
            return pattern.finditer(source, start, end)

    monkeypatch.setattr(library_arrays, "_ARRAY", Scan())
    body = "float a = 0;\n" * 100
    assert _declarations(body) == ([], [])
    assert _declarations("array<float, 2> tile;" + body)[0] == [("tile", "float", 0)]
    assert sum(searched) <= len("array<")
