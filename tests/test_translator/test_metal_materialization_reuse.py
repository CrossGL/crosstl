"""Repeated lookups in the same generated Metal source keep declaration visibility."""

from crosstl.backend.Metal.preprocessor import MetalPreprocessor
from crosstl.project import metal_declaration_scopes, metal_expression_types, pipeline


def test_inherited_helpers_share_source_queries_but_keep_their_argument_types(
    monkeypatch,
):
    source = """
        template <typename T> T helper(T x) { return x; }
        template <typename T> T use(T x) { return helper(x); }
        float first(float x) { auto y = abs(x); return helper(y); }
        float second(float x) { auto y = abs(x); return helper(y); }
        float third(int x) { auto y = abs(x); return helper(y); }
    """
    preprocessor = MetalPreprocessor()
    templates = {t.name: t for t in preprocessor._find_template_functions(source)}
    contexts = [
        pipeline._SourceInstantiationTemplateContext(
            templates["use"], name, {"T": "float"}, {"T": "source-instantiation"}
        )
        for name in ("first", "second", "third")
    ]
    scans = []
    mask = metal_expression_types.mask_comments_and_literals

    def record(text):
        scans.append(text)
        return mask(text)

    monkeypatch.setattr(metal_expression_types, "mask_comments_and_literals", record)
    result = pipeline._materialize_inherited_source_template_helpers(
        preprocessor=preprocessor,
        materialized=source,
        templates_by_name=templates,
        source_contexts=contexts,
        existing_materialized_names={},
    )
    assert result.text.count("return helper_float(y);") == 2
    assert "third(int x) { auto y = abs(x); return helper(y); }" in result.text
    assert scans.count(source) == 1


def test_source_types_change_with_new_text_or_fields():
    cache = pipeline._MetalMaterializationTypeEnvironmentCache()
    source = "/* float abs(float x) { return x; } */"
    old = cache.source_types_of(source, cache.struct_fields_by_name)
    assert not old.defines("abs")
    assert cache.source_types_of(source, cache.struct_fields_by_name) is old
    source += "float abs(float x) { return x; }"
    changed = cache.source_types_of(source, cache.struct_fields_by_name)
    assert changed.defines("abs")
    fields = {"Point": {"x": "float"}}
    assert cache.source_types_of(source, fields).struct_fields == fields
    assert not old.struct_fields


def test_alias_pass_scans_each_block_once_and_uses_only_earlier_constants(monkeypatch):
    source = """
        void run() {
            using Scalar = float;
            constexpr int Width = 4;
            struct Fragment_Scalar_Width { Scalar value; };
            Fragment_Scalar_Width before;
            constexpr int Height = Width + 1;
            struct Row_Scalar_Height { Scalar value; };
            Row_Scalar_Height after;
        }
    """
    calls = []
    scan = metal_declaration_scopes._scan

    def record(text, start, stop):
        calls.append((start, stop))
        return scan(text, start, stop)

    monkeypatch.setattr(metal_declaration_scopes, "_scan", record)
    result = pipeline._inline_metal_concrete_using_template_aliases(
        MetalPreprocessor(), source, []
    )
    assert "Fragment_float_4 before;" in result
    assert "Row_float_5 after;" in result
    assert len([start for start, stop in calls if start == source.index("{") + 1]) == 1


def test_constant_lookups_match_a_fresh_prefix_in_either_order():
    source = """{
        constexpr int Width = 2; // constexpr int Other = 4;
        const char* text = "int N = 0; }";
        if (int Test = 1; Test) { constexpr int Width = 12; }
        for (int i = 0; i < Width; ++i) { int Nested = i; }
        constexpr int Height = Width + 3;
    }"""
    scans = {}
    for block in pipeline._metal_block_spans(MetalPreprocessor(), source):
        start, end = block
        for position in range(end - 1, start, -1):
            expected = {}
            for a, b in metal_declaration_scopes.statement_spans(
                source, start + 1, position
            ):
                binding = pipeline._metal_local_constant_declaration(
                    source[a:b], expected
                )
                if binding is not None:
                    expected[binding[0]] = binding[1]
            assert (
                pipeline._metal_local_integer_constants_before(
                    source, block, position, scans
                )
                == expected
            )
    assert len(scans) == 3


def test_call_sites_share_the_return_table_without_enumerating_it(monkeypatch):
    source = "void run() { auto x = helper(); auto y = x; }"
    preprocessor = MetalPreprocessor()
    (function,) = preprocessor._find_non_template_function_definitions(source, [])
    cache = pipeline._MetalMaterializationTypeEnvironmentCache()
    original = {"helper": "float", **{f"other{i}": "int" for i in range(400)}}
    table = metal_expression_types.MetalReturnTypes(original)
    original["helper"] = "half"

    def unexpected_scan(self):
        raise AssertionError(
            "a call site should look up only the return types it needs"
        )

    monkeypatch.setattr(
        metal_expression_types.MetalReturnTypes, "__iter__", unexpected_scan
    )
    for position in (source.index("auto y"), None, source.index("auto y")):
        result = pipeline._metal_function_type_environment(
            preprocessor, source, function, table, cache=cache, position=position
        )
        assert result["x"] == "float"
        assert ("y" in result) == (position is None)
        result["x"] = "uint"
    assert len(cache.environments) == 2


def test_changed_returns_do_not_use_an_earlier_specialization():
    source = "void run() { auto x = helper(); }"
    preprocessor = MetalPreprocessor()
    (function,) = preprocessor._find_non_template_function_definitions(source, [])
    cache = pipeline._MetalMaterializationTypeEnvironmentCache()

    def inferred(returns):
        return pipeline._metal_function_type_environment(
            preprocessor, source, function, returns, cache=cache
        )["x"]

    table = {"helper": "uint"}
    before = metal_expression_types.MetalReturnTypes(table)
    assert inferred(before) == inferred(table) == "uint"
    table["helper"] = "float"
    after = metal_expression_types.MetalReturnTypes(table)
    assert inferred(after) == inferred(table) == "float"
    assert inferred(before) == "uint"
    table["helper"] = "half"
    assert inferred(table) == "half"
    assert inferred(after) == "float"


def test_qualified_aliases_resolve_only_used_materialized_structures(monkeypatch):
    source = """
        template<class T> struct Box { using Kind = typename Span_float::Kind; };
        typename Span_float::Kind before;
        Span_half :: Kind after;
        Span_float /* owner */ :: /* member */ Kind transformed;
        Span_float::Kindly longer;
        MySpan_float::Kind other;
        outer::Span_float::Kind qualified;
        Span_float::Kind repeated;
        const char* s = "typename Span_half::Kind";
        // Span_float::Kind
        /* Span_float::Kind */
        struct Span_float { using Kind = float; };
        struct Span_half { using Kind = half; };
        struct Span_int { using Kind = int; };
        struct Ordinary { using Kind = uint; };
        Ordinary::Kind plain;
    """
    pp = MetalPreprocessor()
    pp._materialized_struct_specializations = dict.fromkeys(
        ("Span_float", "Span_half", "Span_int")
    )
    calls = []
    resolve = pp._resolved_static_data_member_initializers

    def record(struct):
        calls.append(struct.name)
        return resolve(struct)

    monkeypatch.setattr(pp, "_resolved_static_data_member_initializers", record)
    result = pipeline._inline_metal_concrete_using_template_aliases(
        pp, source, pp._find_template_declaration_spans(source)
    )
    expected = (
        source.replace("typename Span_float::Kind before", "float before")
        .replace("Span_half :: Kind after", "half after")
        .replace(
            "Span_float /* owner */ :: /* member */ Kind transformed",
            "float transformed",
        )
        .replace("Span_float::Kind repeated", "float repeated")
    )
    assert result == expected
    assert calls == ["Span_float", "Span_half"]


def test_qualified_alias_ignores_ambiguous_concrete_owner():
    source = """
        namespace One { struct Span_T { using Kind = int; }; }
        namespace Two { struct Span_T { using Kind = uint; }; }
        Span_T::Kind ambiguous;
    """
    pp = MetalPreprocessor()
    pp._materialized_struct_specializations = {"Span_T": None}
    assert (
        pipeline._inline_metal_concrete_using_template_aliases(pp, source, []) == source
    )


def test_qualified_type_spans_include_typename_and_keep_distinct_owners():
    from crosstl.project.metal_source_scans import qualified_type_uses

    text = "typename A :: A :: A; namespace_name:: B :: Type; B::Type"
    uses = qualified_type_uses(text, {"A", "B"})
    assert {key: [text[i:j] for i, j in spans] for key, spans in uses.items()} == {
        ("A", "A"): ["typename A :: A"],
        ("B", "Type"): ["B :: Type", "B::Type"],
    }


def test_placeholder_struct_references_must_be_outside_the_definition():
    source = """
        struct Drop_T { Drop_T* next; };
        struct DropTail_value { int value; };
        Before_T* before;
        struct Before_T { int a; };
        struct After_T { int b; };
        After_T* after;
        struct Bound_element { int c; };
        struct Plain_value { int d; };
        typedef struct Alias_T { int e; } Alias;
    """
    result = pipeline._metal_prune_unused_placeholder_concrete_structs(
        MetalPreprocessor(), source, {"element"}
    )
    assert result == source.replace("struct Drop_T { Drop_T* next; };", "").replace(
        "struct Bound_element { int c; };", ""
    )


def test_placeholder_struct_names_keep_word_boundaries_and_duplicate_definitions():
    source = """
        namespace first { struct Pair_T { int a; }; }
        namespace second { struct Pair_T { int b; }; }
        struct Item_T { int x; };
        struct Item_TT { int y; };
        Item_TT item;
        int preItem_T, Item_T_suffix, Item_T2, Item_Té;
    """
    result = pipeline._metal_prune_unused_placeholder_concrete_structs(
        MetalPreprocessor(), source, set()
    )
    assert result == source.replace("struct Item_T { int x; };", "")


def test_placeholder_struct_uses_do_not_copy_the_source_for_each_name():
    class Source(str):
        copied = 0

        def __getitem__(self, item):
            value = super().__getitem__(item)
            if isinstance(item, slice):
                self.copied += len(value)
            return value

    source = Source(
        "".join(
            f"struct Value{i}_T {{ int x; }}; Value{i}_T v{i};\n" for i in range(40)
        )
    )
    preprocessor = MetalPreprocessor()
    # Isolate the lookup from the initial scan of the declarations.
    assert len(preprocessor._find_concrete_struct_definitions(source)) == 40
    source.copied = 0
    assert (
        pipeline._metal_prune_unused_placeholder_concrete_structs(
            preprocessor, source, set()
        )
        is source
    )
    assert source.copied <= len(source)
