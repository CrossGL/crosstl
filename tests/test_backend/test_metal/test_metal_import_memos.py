"""Analyses the Metal importer computes once per source text must answer as a fresh computation would."""

from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

SOURCE = """
struct Inner { float x; float scale() const { return x * 2.0f; } };
namespace detail { struct Outer { Inner inner; int count; }; }
template <typename T> struct Box { T value; };
union Bits { uint u; float f; };
"""


def test_struct_definitions_match_a_fresh_scan_on_every_call():
    preprocessor = MetalPreprocessor()
    fresh = preprocessor._scan_concrete_struct_definitions(SOURCE)

    first = preprocessor._find_concrete_struct_definitions(SOURCE)
    second = preprocessor._find_concrete_struct_definitions(SOURCE)

    assert [definition.qualified_name for definition in first] == [
        "Inner",
        "detail::Outer",
        "Bits",
    ]
    assert first == fresh
    assert second == fresh
    assert first is not second


def test_rebinding_a_returned_definition_leaves_later_results_unchanged():
    preprocessor = MetalPreprocessor()
    first = preprocessor._find_concrete_struct_definitions(SOURCE)
    expected = [definition.span for definition in first]

    # Template probes rebase a synthetic definition onto the template's span.
    first[0].span = (1, 2)
    first.clear()

    later = preprocessor._find_concrete_struct_definitions(SOURCE)
    assert [definition.span for definition in later] == expected


def test_struct_definitions_follow_the_source_text():
    preprocessor = MetalPreprocessor()
    preprocessor._find_concrete_struct_definitions(SOURCE)
    changed = SOURCE.replace("struct Inner", "struct Renamed")

    names = [
        definition.name
        for definition in preprocessor._find_concrete_struct_definitions(changed)
    ]

    assert names == ["Renamed", "Outer", "Bits"]


def test_sanitized_template_names_keep_the_first_spelling_per_spelling_table():
    converter = MetalToCrossGLConverter()
    converter.template_name_spellings = {}

    first = converter.sanitize_identifier("Box<uint>")
    assert converter.sanitize_identifier("Box<uint32_t>") == first
    assert converter.sanitize_identifier("Box<uint>") == first
    assert converter.sanitize_identifier("a::b") == "a_u3a_u3ab"
    assert converter.sanitize_identifier("plain") == "plain"

    # A new program starts a new spelling table, so the other spelling may name the specialization now.
    converter.template_name_spellings = {}
    assert converter.sanitize_identifier("Box<uint32_t>") != first
    assert converter.sanitize_identifier("Box<uint>") == converter.sanitize_identifier(
        "Box<uint32_t>"
    )


def test_partial_constraints_share_definitions_only_for_the_same_source(monkeypatch):
    processor = MetalPreprocessor()
    snapshots = []
    evaluate = processor._evaluate_boolean_constraint

    def record(*args, **kwargs):
        snapshots.append(kwargs["structs"])
        return evaluate(*args, **kwargs)

    monkeypatch.setattr(processor, "_evaluate_boolean_constraint", record)
    source = """
        struct Traits { using Offset = int; };
        template <typename T> struct Box { T data; };
    """

    def result(code, argument):
        (template,) = processor._find_template_structs(code)
        return processor._constrained_partial_struct_argument(
            "enable_if_t<is_same_v<T, int>, Traits::Offset>",
            {"T": argument},
            template,
            code,
            len(code),
        )

    assert result(source, "int") == "int"
    assert result(source, "half") is None
    assert snapshots[0] is snapshots[1]
    assert result(source.replace("Offset = int", "Offset = float"), "int") == "float"
    assert snapshots[-1] is not snapshots[0]


def test_reachable_functions_are_found_once_per_source_and_question(monkeypatch):
    processor = MetalPreprocessor()
    find = processor._find_reachable_function_spans
    searches = []

    def record(code, excluded_spans):
        searches.append(code)
        return find(code, excluded_spans)

    monkeypatch.setattr(processor, "_find_reachable_function_spans", record)
    source = """
        float unused(float x) { return x; }
        float helper(float x) { return x * 2.0f; }
        kernel void k(device float* o [[buffer(0)]]) { o[0] = helper(1.0f); }
    """

    def names(code, excluded_spans=()):
        spans = processor._reachable_function_spans(code, list(excluded_spans))
        return [code[start:end].partition("(")[0].split()[-1] for start, end in spans]

    assert names(source) == ["helper", "k"]
    # What a caller does to the list it gets changes no later answer.
    processor._reachable_function_spans(source, []).clear()
    assert names(source) == ["helper", "k"]
    assert len(searches) == 1
    assert names(source.replace("helper(1.0f)", "unused(1.0f)")) == ["unused", "k"]
    monkeypatch.setattr(
        processor, "_additional_reachability_roots", frozenset({"unused"})
    )
    assert names(source) == ["unused", "helper", "k"]
    assert len(searches) == 3
    assert processor._reachable_function_spans("float f() { return 1.0f; }", []) is None
