"""Metal alias expansion reuses declarations and references for unchanged source."""

from collections import Counter

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.project import pipeline


@pytest.mark.parametrize("member", [False, True])
def test_one_alias_scan_per_revision(monkeypatch, member):
    declarations = Counter()
    references = Counter()
    collect = pipeline._metal_template_alias_declarations
    match = pipeline._metal_template_alias_reference_matches

    def count_declarations(processor, source):
        declarations[source] += 1
        return collect(processor, source)

    def count_references(processor, source, aliases):
        references[source] += 1
        return match(processor, source, aliases)

    monkeypatch.setattr(
        pipeline, "_metal_template_alias_declarations", count_declarations
    )
    monkeypatch.setattr(
        pipeline, "_metal_template_alias_reference_matches", count_references
    )
    if member:
        rewrite = pipeline._canonicalize_metal_struct_template_aliases
        source = "struct Tile { template<class T> using Row = vec<T, 2>; }; Tile::Row<float> value;"
    else:
        rewrite = pipeline._canonicalize_metal_template_aliases
        source = "template<class T> using Row = vec<T, 2>; Row<float> value;"
    output = rewrite(MetalPreprocessor(), source)
    assert "vec<float, 2> value;" in output
    assert ("using Row" in output) is member
    assert len(declarations) == len(references) == 2
    assert set(declarations.values()) == set(references.values()) == {1}


def test_alias_search_keeps_whole_source_offsets(monkeypatch):
    class Source(str):
        def __getitem__(self, key):
            if isinstance(key, slice) and key.start and key.stop is None:
                pytest.fail("copied the remaining source for each template")
            return super().__getitem__(key)

    prefix = "template <class T> struct Node { T x; };\n" * 80
    alias = "template <typename U> using Wrap = Node<U>;"
    source = prefix + alias + "\nWrap<int> use;"
    mask = pipeline._masked_metal_non_code_text
    monkeypatch.setattr(
        pipeline, "_masked_metal_non_code_text", lambda text: Source(mask(text))
    )
    (decl,) = pipeline._metal_template_alias_declarations(MetalPreprocessor(), source)
    assert decl.span == (len(prefix), len(prefix) + len(alias))
    assert decl.target == "Node<U>"
    assert decl.name == "Wrap"


@pytest.mark.parametrize(
    "source",
    [
        "template <typename T> struct Plain { T x; };",
        "using Index = int;",
        'const char *s = "template<class T> using X = T;"; // using Y = int;',
    ],
)
def test_no_owner_scan_for_source_without_template_aliases(monkeypatch, source):
    processor = MetalPreprocessor()

    def unused(*args):
        pytest.fail("an alias owner was sought before finding an alias")

    monkeypatch.setattr(processor, "_find_concrete_struct_definitions", unused)
    assert pipeline._metal_template_alias_declarations(processor, source) == []


def test_alias_cycle_retains_referenced_declarations():
    source = """
    template<class T> using A = B<T>;
    template<class T> using B = A<T>;
    template<class T> using Unused = A<T>;
    A<int> value;
    """
    result = pipeline._canonicalize_metal_template_aliases(MetalPreprocessor(), source)
    assert "using A = B<T>;" in result and "using B = A<T>;" in result
    assert "Unused" not in result
    assert "A<int> value;" in result
