"""Materializing one Metal declaration need not parse unrelated structs again."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.backend.Metal.source_analysis_cache import FRAGMENT_LENGTH_LIMIT

PAD = " " * FRAGMENT_LENGTH_LIMIT
RECORD = "struct S { using T = float; T x; T get() const { return x; } };"
SOURCE = "namespace A { " + RECORD + " }"


def test_only_reparse_the_changed_definition(monkeypatch):
    processor = MetalPreprocessor()
    split = processor._split_struct_body
    visited = []

    def counted(name, *args, **kwargs):
        visited.append(name)
        return split(name, *args, **kwargs)

    monkeypatch.setattr(processor, "_split_struct_body", counted)
    first = PAD + SOURCE + "struct W { int i; };"
    second = first.replace("int i", "int j")
    original = processor._find_concrete_struct_definitions(first)
    original[0].span = (0, 0)
    visited.clear()
    actual = processor._find_concrete_struct_definitions(second)
    assert actual == MetalPreprocessor()._find_concrete_struct_definitions(second)
    assert visited == ["W"]


@pytest.mark.parametrize(
    "edited",
    [
        SOURCE.replace("float", "short"),
        SOURCE.replace("A", "B"),
        SOURCE.replace("const", "     "),
        SOURCE.replace("struct", "class "),
        SOURCE.replace("};", "} "),
        SOURCE.replace("x;", "y;"),
        " " + SOURCE,
        "struct Outer { " + RECORD + " };",
    ],
)
def test_changed_context_or_spelling_matches_a_cold_scan(edited):
    processor = MetalPreprocessor()
    processor._find_concrete_struct_definitions(PAD + SOURCE)
    actual = processor._find_concrete_struct_definitions(PAD + edited)
    expected = MetalPreprocessor()._find_concrete_struct_definitions(PAD + edited)
    assert actual == expected
