"""Only candidate template names need lexical lookup in a Metal translation unit."""

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.project import pipeline


def _matches(source, *, relocated=()):
    preprocessor = MetalPreprocessor()
    declarations = pipeline._metal_template_alias_declarations(preprocessor, source)
    matches = pipeline._metal_template_alias_reference_matches(
        preprocessor,
        source,
        declarations,
        relocated_reference_spans=relocated,
    )
    return [
        (source[m.start : m.end], m.declaration.qualified_name, m.relocated_fallback)
        for m in matches
    ]


def test_unrelated_templates_require_no_namespace_lookups(monkeypatch):
    source = """
namespace a {
    template <int N> using Row = array<float, N>;
    template <int N> using Grid = array<Row<N>, N>;
}
"""
    source += "".join(f"other::Vec<{i}> v{i};\n" for i in range(32))
    source += """
    ::a :: Row <3> first;
    a::Grid<4> second;
    using namespace a;
    Row<8> third;
    """
    looked_up = []
    lookup = MetalPreprocessor._namespace_lookup_names

    def track(name, *args, **kwargs):
        looked_up.append(name)
        return lookup(name, *args, **kwargs)

    monkeypatch.setattr(
        MetalPreprocessor, "_namespace_lookup_names", staticmethod(track)
    )
    assert _matches(source) == [
        ("::a :: Row <3>", "a::Row", False),
        ("a::Grid<4>", "a::Grid", False),
        ("Row<8>", "a::Row", False),
    ]
    assert "other::Vec" not in looked_up


def test_same_named_members_and_relocated_aliases_stay_distinct():
    source = """
struct One {
    template <int N> using Row = array<int, N>;
    Row<4> first;
};
struct Two {
    template <int N> using Row = array<uint, N>;
    Row<8> second;
};
namespace ns {
    template <int N> using Column = array<float, N>;
}
Column<2> outside;
Column<3> relocated;
Column<4> after;
"""
    start = source.index("Column<3>")
    end = source.index("Column<4>")
    assert _matches(source, relocated=[(start, end)]) == [
        ("Row<4>", "One::Row", False),
        ("Row<8>", "Two::Row", False),
        ("Column<3>", "ns::Column", True),
    ]
