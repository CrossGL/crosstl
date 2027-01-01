"""Delimiter scans preserve source offsets while skipping unrelated text."""

import pytest

from crosstl.backend.Metal.preprocessor import MetalPreprocessor


@pytest.mark.parametrize(
    "source",
    [
        "declaration name;",
        "type<other<int>, value> name;",
        'call(";", nested(1; 2));',
        "array[index; other];",
        "/* ; */ declaration // ;\n;",
        "int operator<(int rhs);",
        "int operator /* < ; */ <<=(int rhs);",
        "int operator // < ;\n<=>(int rhs);",
        "type<other<int>> operator>>(int rhs);",
        "name / other;",
        r"""call("escaped\";", '\'');""",
    ],
)
def test_top_level_delimiter_preserves_nested_and_quoted_offsets(source):
    assert MetalPreprocessor()._find_next_top_level_char(source, 0, ";") == (
        len(source) - 1
    )


@pytest.mark.parametrize("target", ["{", ";", ":", "[", "]", ".", "-", "^", "\\"])
def test_top_level_search_escapes_target_and_honors_start(target):
    source = target + " ignored text " + target
    assert MetalPreprocessor()._find_next_top_level_char(source, 1, target) == (
        len(source) - 1
    )


@pytest.mark.parametrize("track_angles", [False, True])
def test_top_level_search_preserves_angle_tracking_policy(track_angles):
    source = "type<value; other>;"
    result = MetalPreprocessor()._find_next_top_level_char(
        source, 0, ";", track_angles=track_angles
    )
    assert result == (source.rfind(";") if track_angles else source.find(";"))


@pytest.mark.parametrize("target,stop", [("{", ";"), (";", "{")])
@pytest.mark.parametrize(
    "header",
    [
        "type name",
        "name<other<int; 2>> function()",
        '[[attribute("{;}")]] type name',
        "type name[sizeof(value; other)]",
        "type name /* { ; */ // { ;\n",
        "type operator /* { ; */ <<=(int value)",
    ],
)
def test_declaration_search_stops_only_at_top_level_terminators(target, stop, header):
    processor = MetalPreprocessor()
    source = header + stop + " unrelated declaration " + target
    assert processor._find_next_top_level_char(source, 0, target) == len(source) - 1
    assert processor._find_next_top_level_char(source, 0, target, stop_at=stop) is None
    source = header + target + " unrelated declaration " + stop
    assert processor._find_next_top_level_char(source, 0, target, stop_at=stop) == len(
        header
    )


@pytest.mark.parametrize("target,stop", [("{", ";"), (";", "{")])
def test_declaration_terminator_does_not_scan_later_declarations(target, stop):
    class BoundedSource(str):
        def __getitem__(self, key):
            if isinstance(key, int):
                assert key <= self.index(stop), "Read beyond the declaration terminator"
            return super().__getitem__(key)

    source = BoundedSource("name" + stop + " unrelated_identifier " * 4096 + target)
    assert (
        MetalPreprocessor()._find_next_top_level_char(source, 0, target, stop_at=stop)
        is None
    )


@pytest.mark.parametrize(
    "kind", ["struct", "function", "trait", "span", "specialization"]
)
def test_forward_declarations_preserve_later_template_bodies(kind):
    source = """
template<class T> struct Forward;
template<class T> T forward(T value);
template<class T> struct Defined { using type = T; T value; };
template<class T> T defined(T value) { return value; }
template<> int forward<int>(int value);
template<> int defined<int>(int value) { return value + 1; }
"""
    processor = MetalPreprocessor()
    if kind == "struct":
        records = processor._find_template_structs(
            source, include_forward_declarations=True
        )
        assert [(item.name, item.is_forward_declaration) for item in records] == [
            ("Forward", True),
            ("Defined", False),
        ]
    elif kind == "function":
        assert [item.name for item in processor._find_template_functions(source)] == [
            "defined"
        ]
    elif kind == "trait":
        assert processor._find_template_type_traits(source)["Defined"]["default"] == "T"
    elif kind == "span":
        assert len(processor._find_template_declaration_spans(source)) == 6
    else:
        assert processor._find_explicit_template_specialization_keys(source) == {
            ("forward", ("int",)),
            ("defined", ("int",)),
        }


@pytest.mark.parametrize("suffix", ["", "// ;", "/* ;", '"; tail', "'; tail"])
def test_top_level_search_does_not_use_unterminated_comment_or_literal(suffix):
    assert (
        MetalPreprocessor()._find_next_top_level_char("name " + suffix, 0, ";") is None
    )


@pytest.mark.parametrize("opener,closer", [("(", ")"), ("{", "}"), ("[", "]")])
@pytest.mark.parametrize(
    "body",
    [
        "identifier text",
        '"{}[]()"',
        "'(' + ')'",
        "/* {}[]() */ name",
        "// {}[]()\n name",
        "a / b",
        r'"escaped\"()"',
    ],
)
def test_matching_delimiter_preserves_nested_and_quoted_offsets(opener, closer, body):
    source = "prefix " + opener + body + opener + body + closer + closer + " suffix"
    assert MetalPreprocessor()._find_matching_delimiter(source, 7, opener, closer) == (
        len(source) - len(" suffix") - 1
    )


@pytest.mark.parametrize("source", ["(text", "(// )", "(/* )", '(" )', "(' )"])
def test_matching_delimiter_rejects_unclosed_source(source):
    assert MetalPreprocessor()._find_matching_delimiter(source, 0, "(", ")") is None


@pytest.mark.parametrize(
    "argument",
    [
        "float",
        "nested<float, other<int>>",
        "(1 > 2)",
        "(1 < 2)",
        "(1 << 2)",
        "array[(1 > 2)]",
        "value{(1 > 2)}",
        '"quoted>text"',
        "/* > */ float",
        "// >\n float",
    ],
)
def test_template_delimiter_preserves_expression_contexts(argument):
    source = "type<" + argument + "> suffix"
    assert MetalPreprocessor()._find_matching_angle(source, 4) == len(source) - 8


@pytest.mark.parametrize(
    "source",
    [
        "if (a < b) { c = d > e; }",
        "x[a < b] = c > d;",
        "{ x = a < b; } y = c > d;",
        "for (uint i = 0; i < n; ++i) { m = p > q; }",
        "x = a < b; y = c > d;",
    ],
)
def test_comparison_angle_does_not_close_at_a_later_greater_than(source):
    assert MetalPreprocessor()._find_matching_angle(source, source.index("<")) is None


@pytest.mark.parametrize("argument", ["[]{ return 1; }()", "int{3}", "S{ {1}, 2 }"])
def test_template_delimiter_keeps_braced_semicolons_and_initializers(argument):
    source = "type<" + argument + "> suffix"
    assert MetalPreprocessor()._find_matching_angle(source, 4) == len(source) - 8


@pytest.mark.parametrize("closer", [")", "]", "}", ";"])
def test_comparison_angle_stops_at_its_enclosing_delimiter(closer):
    tail = "ordinary_identifier > other " * 4096
    source = _IndexedSource("a < b" + closer + tail)
    assert MetalPreprocessor()._find_matching_angle(source, 2) is None
    assert source.accesses < 20


class _IndexedSource(str):
    accesses = 0

    def __getitem__(self, key):
        self.accesses += 1
        return super().__getitem__(key)


@pytest.mark.parametrize(
    "kind", ["top-level", "matching", "template", "comments", "scopes"]
)
def test_delimiter_search_skips_long_unrelated_runs(kind):
    text = "ordinary_identifier " * 4096
    preprocessor = MetalPreprocessor()
    if kind == "top-level":
        source = _IndexedSource(text + ";")
        result = preprocessor._find_next_top_level_char(source, 0, ";")
    elif kind == "matching":
        source = _IndexedSource("(" + text + ")")
        result = preprocessor._find_matching_delimiter(source, 0, "(", ")")
    elif kind == "template":
        source = _IndexedSource("<" + text + ">")
        result = preprocessor._find_matching_angle(source, 0)
    elif kind == "comments":
        source = _IndexedSource(text)
        assert preprocessor._scan_comment_and_literal_spans(source) == []
        result = len(source) - 1
    else:
        source = _IndexedSource("{" + text + "}")
        assert preprocessor._scan_lexical_brace_scopes(source) == [
            (0, len(source)),
            (1, len(source) - 1),
        ]
        result = len(source) - 1
    assert result == len(source) - 1
    assert source.accesses < 20


@pytest.mark.parametrize("span", ['"{}"', "'{'", "/* {} */", "// {}\n"])
def test_lexical_scans_ignore_braces_in_comments_and_literals(span):
    source = "void f() {" + span + " { body } }"
    end = 10 + len(span.rstrip("\n"))
    assert MetalPreprocessor()._scan_comment_and_literal_spans(source) == [(10, end)]
    assert MetalPreprocessor()._scan_lexical_brace_scopes(source) == [
        (0, len(source)),
        (source.rfind("{") + 1, source.index("}", end)),
        (10, len(source) - 1),
    ]


@pytest.mark.parametrize("suffix", ['" }', "' }", "/* }", "// }"])
def test_lexical_scans_preserve_unterminated_trivia(suffix):
    source = "void f() { " + suffix
    preprocessor = MetalPreprocessor()
    assert preprocessor._scan_comment_and_literal_spans(source) == [(11, len(source))]
    assert preprocessor._scan_lexical_brace_scopes(source) == [(0, len(source))]


def test_masking_source_with_no_comments_or_literals_needs_no_copy():
    source = "float result = a / b;\n" * 4096
    assert MetalPreprocessor()._mask_comments_and_literals(source) is source


@pytest.mark.parametrize(
    "hidden",
    [
        '/* α\nβ */"quote: \\""\n// trailing \r\n',
        "'x'/* adjacent */'\\''",
        '"line\\\ncontinued"',
        "/* unterminated\ncomment",
        '"dangling escape\\',
    ],
)
def test_masked_spans_keep_every_offset_and_newline(hidden):
    prefix = "float x = y / z; "
    expected = "".join("\n" if char == "\n" else " " for char in hidden)
    assert (
        MetalPreprocessor()._mask_comments_and_literals(prefix + hidden)
        == prefix + expected
    )


def test_delimiter_setup_depends_on_scan_rules_instead_of_source_count(monkeypatch):
    import re
    from unittest.mock import Mock

    from crosstl.backend.Metal.preprocessing import source_text

    expressions = Mock(wraps=re)
    monkeypatch.setattr(source_text, "re", expressions)
    scanner = MetalPreprocessor()
    for i in range(64):
        code = f"arg_{i}(x[0], /* ) */ y); <T; U> = value;"
        start = code.index("(")
        assert scanner._find_matching_delimiter(code, start, "(", ")") == code.index(
            ");"
        )
        assert scanner._find_next_top_level_char(code, 0, ";") == code.index(";")
        offset = code.index("<")
        search = scanner._find_next_top_level_char
        assert search(code, offset, ";") == code.rindex(";")
        assert search(code, offset, ";", stop_at="=") is None
        assert search(code, offset, ";", track_angles=False) == code.index(";", offset)

    assert expressions.escape.call_count <= 4


@pytest.mark.parametrize("first", ["namespace", "lexical"])
def test_namespace_and_ordinary_braces_share_the_literal_scan(monkeypatch, first):
    processor = MetalPreprocessor()
    source = (
        'namespace outer { const char *s = "} namespace fake {"; '
        "namespace /* } */ inner::detail { void f() { } } }"
    )
    calls = []
    read_string = processor._read_string

    def counted(text, start):
        calls.append(start)
        return read_string(text, start)

    monkeypatch.setattr(processor, "_read_string", counted)
    if first == "namespace":
        processor._find_namespace_spans(source)
    else:
        processor._find_lexical_brace_scopes(source)

    inner = source.index("void f()") - 1, source.rindex("} }")
    outer = source.index("{") + 1, len(source) - 1
    assert processor._find_namespace_spans(source) == [
        (*inner, "outer::inner::detail"),
        (*outer, "outer"),
    ]
    assert processor._find_lexical_brace_scopes(source) == [
        (0, len(source)),
        (source.index("f() {") + len("f() {"), source.index("} }")),
        inner,
        outer,
    ]
    assert calls == [source.index('"')]


def test_function_scan_reuses_complete_namespace_and_body_scopes(monkeypatch):
    source = """
    namespace outer {
      // ignore }
      namespace /* } */ inner {
        void helper() { const char *s = "} {"; if (true) {} }
        kernel void apply() { /* } */ helper(); }
      }
    }
    """
    processor = MetalPreprocessor()

    def unexpected(*args):
        pytest.fail("matched a body whose closing brace was already known")

    monkeypatch.setattr(processor, "_find_matching_brace", unexpected)
    functions = processor._find_non_template_function_definitions(source, [])
    assert [(fn.name, fn.is_entry) for fn in functions] == [
        ("helper", False),
        ("apply", True),
    ]
    assert [source[slice(*fn.body_span)].strip() for fn in functions] == [
        'const char *s = "} {"; if (true) {}',
        "/* } */ helper();",
    ]
    for fn in functions:
        assert source[fn.span[1] - 1] == "}"
    start, end = functions[0].body_span
    remaining = processor._find_non_template_function_definitions(
        source, [(start - 1, end + 1)]
    )
    assert [fn.name for fn in remaining] == ["apply"]


def test_function_scan_keeps_the_stop_at_an_unclosed_body():
    processor = MetalPreprocessor()
    complete = "void before() {}"
    broken = complete + " namespace A { namespace B { void hidden() {} }"
    assert processor._find_lexical_brace_scopes(broken)
    assert [
        f.name for f in processor._find_non_template_function_definitions(broken, [])
    ] == ["before"]
    # A later scan on the same processor must use the new source's offsets.
    repaired = broken + " }"
    assert [
        f.name for f in processor._find_non_template_function_definitions(repaired, [])
    ] == ["before", "hidden"]


@pytest.mark.parametrize("prefix", ("x", "1", "_", "μ"))
def test_operator_suffix_inside_a_name_keeps_the_template_angle(prefix):
    source = prefix + "operator<Cell{1}> item {2};"
    find = MetalPreprocessor()._find_next_top_level_char
    assert find(source, 1, "{") == source.rindex("{")
    declared = "operator /* { */ <(Cell other) { return 0; }"
    assert find(declared, 0, "{") == declared.rindex("{")


def test_complete_nested_namespaces_keep_offsets_under_an_unclosed_parent():
    processor = MetalPreprocessor()
    source = (
        "xnamespace wrong {} namespace先 wrong {} // namespace wrong {\n"
        "namespace A { namespace { namespace B { int x; } } namespace C {}"
    )
    first = source.index(" int x;")
    anonymous = source.index(" namespace B")
    assert processor._find_namespace_spans(source) == [
        (first, source.index("}", first), "A::B"),
        (anonymous, source.index("} namespace C"), "A"),
        (len(source) - 1, len(source) - 1, "A::C"),
    ]
    assert processor._source_analysis(source).anonymous_namespace_spans == [
        (anonymous, source.index("} namespace C"))
    ]
