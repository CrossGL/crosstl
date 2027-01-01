"""Keyword searches keep the original source offsets and identifier boundaries."""

import re

import pytest

from crosstl.backend.Metal.function_arguments import _member_type_aliases
from crosstl.backend.Metal.name_patterns import TYPEDEF_PREFIX, USING_PREFIX
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize(
    "keyword, pattern", [("using", USING_PREFIX), ("typedef", TYPEDEF_PREFIX)]
)
def test_keyword_search_can_skip_to_the_literal(keyword, pattern):
    assert pattern.startswith(keyword)
    source = " ".join(
        prefix + keyword + " Cell;"
        for prefix in (
            "",
            "ns::",
            ".",
            "_",
            "1",
            "λ",
            "²",
            "３",
            "\u0301",
            keyword[0] * 8000,
        )
    )
    scan = re.compile(pattern + r"\s+Cell;")
    original = re.compile(r"\b" + keyword + r"\s+Cell;")
    # Even a search starting on the keyword can see a preceding identifier.
    for start in (0, source.index("_" + keyword) + 1):
        assert [m.span() for m in scan.finditer(source, start)] == [
            m.span() for m in original.finditer(source, start)
        ]


def test_aliases_keep_order_and_positions_and_exclude_embedded_keywords():
    code = """λusing Hidden = Cell; ３typedef Cell AlsoHidden;
using First = Cell; typedef First Second;
using\u2003Last = Second;"""
    names = (
        (code.index("using First"), "First", "Cell"),
        (code.index("typedef First"), "Second", "First"),
        (code.index("using\u2003Last"), "Last", "Second"),
    )
    pre = MetalPreprocessor()
    assert pre._scan_local_type_aliases(code) == names
    aliases = pre._collect_struct_type_aliases(code, {"Cell"}, [])
    assert {
        key: (entry.declaration_position, entry.target)
        for key, (entry,) in aliases.items()
    } == {name: (offset, "Cell") for offset, name, _ in names}
    member = " = typename Box<T>::value;"
    assert _member_type_aliases(f"λusing Hidden{member} using Alias{member}") == {
        "Alias"
    }


def test_namespace_directives_use_an_ascii_left_boundary_only():
    code = r"""namespace lib {
        /* using namespace Hidden; */
        const char *s = "quote \" using namespace AlsoHidden;";
        xusing namespace Neither; _using namespace Nope;
        λusing namespace ::inner :: nested;
    }""" + " using\u2003namespace metal;"
    first, second = (
        MetalPreprocessor()._metal_namespace_visibility(code).using_namespace_directives
    )
    assert first.target == "inner::nested"
    assert first.globally_qualified
    assert first.declaration_namespace == "lib"
    assert first.declaration_position == code.index("using namespace ::")
    assert second.target == "metal"
    assert not second.globally_qualified
    assert second.declaration_position == code.index("using\u2003namespace metal")
