"""Local types repeat across Metal specializations, but their bindings depend on each declaration."""

from crosstl.backend.Metal.preprocessing import local_declarations
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


def _bindings(processor, source):
    return processor._collect_local_integral_constant_bindings(
        source, [(0, len(source))]
    )


def test_equal_type_spellings_keep_separate_initializers_and_scopes():
    code = """
void first() {
    constexpr unsigned int n = 4;
    constexpr auto width = n;
    {
        constexpr unsigned int n = 6;
        constexpr auto width = n;
        constexpr unsigned int inner = width + 1;
    }
    constexpr unsigned int outer = width;
}
void second() {
    constexpr int n = -2;
    constexpr auto width = n;
}
"""
    bindings = _bindings(MetalPreprocessor(), code)
    assert [x.value for x in bindings["n"]] == ["4", "6", "-2"]
    assert [x.value for x in bindings["width"]] == ["4", "6", "-2"]
    assert [x.declared_type for x in bindings["width"]] == ["uint", "uint", "int"]
    assert bindings["inner"][0].value == "7"
    assert bindings["outer"][0].value == "4"


def test_repeated_local_types_are_classified_once_per_scan(monkeypatch):
    calls = []
    classify = local_declarations.complete_declared_type

    def record(text, suffix):
        calls.append((text, suffix))
        return classify(text, suffix)

    monkeypatch.setattr(local_declarations, "complete_declared_type", record)
    processor = MetalPreprocessor()
    for code in (
        "void f() { Tile a; Tile b; Tile array[2]; Tile list[3]; }",
        "void g() { Tile list[3]; Tile array[2]; Tile a; Tile b; }",
    ):
        calls.clear()
        bindings = _bindings(processor, code)
        assert bindings["a"][0].declared_type == "Tile"
        assert bindings["b"][0].declared_type == "Tile"
        assert bindings["array"][0].declared_type is None
        assert bindings["list"][0].declared_type is None
        assert calls.count(("Tile", "")) == 1


def test_declarations_after_comments_and_division():
    statements = MetalPreprocessor()._iter_simple_declarations(
        "int a = n / 2; /* comment; */ int b = a / 2; // ignored;\n"
        "for (int j = 0; j < b; ++j) { int c = j / 2; }"
    )
    assert [s.strip() for s in statements if s.strip()] == [
        "int a = n / 2",
        "int b = a / 2",
        "int j = 0",
        "int c = j / 2",
    ]


def test_empty_substitutions_preserve_quoted_text_and_custom_lookups():
    class Constants(dict):
        def get(self, name):
            return "7" if name == "count" else None

    substitute = MetalPreprocessor()._substitute_template_argument_static_constants
    argument = '  count + S::count /* count */ + "count"  '
    assert substitute(argument, {}) == 'count + S::count /* count */ + "count"'
    assert substitute(argument, Constants()) == '7 + S::count /* count */ + "count"'
