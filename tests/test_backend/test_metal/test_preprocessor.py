import random
import re

import pytest

from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser
from crosstl.backend.Metal.preprocessing.support import (
    _MetalAddressableValueType,
    _MetalIntegralConstantBinding,
)
from crosstl.backend.Metal.preprocessor import (
    CONTAINING_SPAN_CACHE_LIMIT,
    LEXICAL_SCOPE_CACHE_LIMIT,
    SOURCE_ANALYSIS_CACHE_LIMIT,
    MetalMacroExpansionError,
    MetalPreprocessor,
    MetalStatelessGlobalElisionError,
    MetalStaticAssertionError,
    MetalStructMethodError,
    MetalTemplateSpecializationError,
    MetalTypeTraitError,
    _MetalTemplateStruct,
)
from crosstl.backend.Metal.source_analysis_cache import (
    FRAGMENT_CACHE_LIMIT,
    FRAGMENT_LENGTH_LIMIT,
)


def token_values(code, **lexer_options):
    return [value for _, value in MetalLexer(code, **lexer_options).tokenize()]


def test_containing_span_preserves_sorted_lookup_boundaries():
    preprocessor = MetalPreprocessor()
    spans = [(2, 5), (8, 13), (20, 24)]

    assert preprocessor._containing_span(1, spans) is None
    assert preprocessor._containing_span(2, spans) == (2, 5)
    assert preprocessor._containing_span(4, spans) == (2, 5)
    assert preprocessor._containing_span(5, spans) is None
    assert preprocessor._containing_span(12, spans) == (8, 13)


def test_containing_span_preserves_unsorted_overlap_order():
    preprocessor = MetalPreprocessor()
    spans = [(10, 20), (0, 15), (30, 40)]

    assert preprocessor._containing_span(12, spans) == (10, 20)
    assert preprocessor._containing_span(5, spans) == (0, 15)


def test_containing_span_indexes_unsorted_overlaps_once(monkeypatch):
    preprocessor = MetalPreprocessor()
    span_count = 4096
    spans = [(index * 4 + 2, index * 4 + 6) for index in reversed(range(span_count))]
    build_count = 0
    original_build = preprocessor._build_containing_span_lookup

    def counted_build(candidate_spans):
        nonlocal build_count
        build_count += 1
        return original_build(candidate_spans)

    monkeypatch.setattr(
        preprocessor,
        "_build_containing_span_lookup",
        counted_build,
    )

    for index in range(span_count):
        position = index * 4 + 3
        expected_span = (index * 4 + 2, index * 4 + 6)
        assert preprocessor._containing_span(position, spans) == expected_span

    assert build_count == 1


def test_containing_span_caches_multiple_span_lists_without_thrashing():
    # The template-materialization scan alternates lookups between two different
    # span lists (template-declaration spans and reachable-function spans) at
    # nearly every source position. A single cache slot thrashed between them and
    # rebuilt its sortedness decision on every call, making the scan quadratic on
    # the large expanded MLX kernels. The cache now keeps one entry per span list
    # keyed by identity, so alternating lookups stay correct AND both lists remain
    # cached at the same time.
    preprocessor = MetalPreprocessor()
    declarations = [(0, 5), (10, 15)]
    reachable = [(2, 8), (20, 25)]

    assert preprocessor._containing_span(3, declarations) == (0, 5)
    assert preprocessor._containing_span(4, reachable) == (2, 8)
    assert preprocessor._containing_span(12, declarations) == (10, 15)
    assert preprocessor._containing_span(22, reachable) == (20, 25)
    assert preprocessor._containing_span(7, declarations) is None
    assert preprocessor._containing_span(9, reachable) is None

    # A single-slot cache could only retain the most recent list; the per-list
    # cache retains both so the alternating lookups never rebuild.
    assert len(preprocessor._containing_span_cache) == 2


def test_containing_span_cache_retention_is_bounded():
    preprocessor = MetalPreprocessor()
    span_lists = [
        [(index * 3, index * 3 + 2)] for index in range(CONTAINING_SPAN_CACHE_LIMIT + 5)
    ]

    for spans in span_lists:
        assert preprocessor._containing_span(spans[0][0], spans) == spans[0]

    assert len(preprocessor._containing_span_cache) == CONTAINING_SPAN_CACHE_LIMIT
    assert id(span_lists[0]) not in preprocessor._containing_span_cache
    assert id(span_lists[-1]) in preprocessor._containing_span_cache


def test_innermost_lexical_scope_preserves_half_open_nested_boundaries():
    preprocessor = MetalPreprocessor()
    scopes = [(0, 30), (1, 10), (3, 7), (12, 20)]

    assert preprocessor._innermost_lexical_scope(scopes, -1, 30) == (0, 30)
    assert preprocessor._innermost_lexical_scope(scopes, 0, 30) == (0, 30)
    assert preprocessor._innermost_lexical_scope(scopes, 1, 30) == (1, 10)
    assert preprocessor._innermost_lexical_scope(scopes, 3, 30) == (3, 7)
    assert preprocessor._innermost_lexical_scope(scopes, 7, 30) == (1, 10)
    assert preprocessor._innermost_lexical_scope(scopes, 10, 30) == (0, 30)
    assert preprocessor._innermost_lexical_scope(scopes, 12, 30) == (12, 20)
    assert preprocessor._innermost_lexical_scope(scopes, 20, 30) == (0, 30)
    assert preprocessor._innermost_lexical_scope(scopes, 30, 30) == (0, 30)


def test_innermost_lexical_scope_indexes_large_sibling_sets_once(monkeypatch):
    preprocessor = MetalPreprocessor()
    sibling_count = 4096
    source_length = sibling_count * 4 + 1
    scopes = [(0, source_length)] + [
        (index * 4 + 1, index * 4 + 3) for index in range(sibling_count)
    ]
    build_count = 0
    original_build = preprocessor._build_lexical_scope_lookup

    def counted_build(candidate_scopes, candidate_source_length):
        nonlocal build_count
        build_count += 1
        return original_build(candidate_scopes, candidate_source_length)

    monkeypatch.setattr(
        preprocessor,
        "_build_lexical_scope_lookup",
        counted_build,
    )

    for index in range(sibling_count):
        position = index * 4 + 2
        assert (
            preprocessor._innermost_lexical_scope(
                scopes,
                position,
                source_length,
            )
            == scopes[index + 1]
        )

    assert build_count == 1


def test_innermost_lexical_scope_cache_retention_is_bounded():
    preprocessor = MetalPreprocessor()
    scope_lists = [
        [(0, index + 3), (1, index + 2)]
        for index in range(LEXICAL_SCOPE_CACHE_LIMIT + 5)
    ]

    for scopes in scope_lists:
        assert (
            preprocessor._innermost_lexical_scope(
                scopes,
                1,
                scopes[0][1],
            )
            == scopes[1]
        )

    assert len(preprocessor._lexical_scope_lookup_cache) == LEXICAL_SCOPE_CACHE_LIMIT
    assert id(scope_lists[0]) not in preprocessor._lexical_scope_lookup_cache
    assert id(scope_lists[-1]) in preprocessor._lexical_scope_lookup_cache


def test_local_integral_constant_lookup_skips_unreferenced_binding_families():
    class UnexpectedBindings(list):
        def __iter__(self):
            raise AssertionError("unreferenced bindings must not be scanned")

    used = _MetalIntegralConstantBinding(
        declaration_position=10,
        scope_start=0,
        scope_end=100,
        value="4",
    )
    bindings = {
        "used": [used],
        "unused": UnexpectedBindings([used]),
    }

    assert MetalPreprocessor._local_integral_constants_at(
        bindings,
        20,
        names={"missing", "used"},
    ) == {"used": "4"}


def test_source_analysis_cache_reuses_equal_snapshots_and_is_bounded(monkeypatch):
    preprocessor = MetalPreprocessor()
    scan_names = (
        "_scan_comment_and_literal_spans",
        "_scan_lexical_brace_scopes",
        "_scan_template_declaration_spans",
        "_scan_namespace_spans",
    )
    scan_counts = {name: 0 for name in scan_names}

    for scan_name in scan_names:
        original = getattr(preprocessor, scan_name)

        def counted(code, *, _name=scan_name, _original=original):
            scan_counts[_name] += 1
            return _original(code)

        monkeypatch.setattr(preprocessor, scan_name, counted)

    source = """
    namespace example {
    template <typename T>
    T identity(T value) {
        const char* brace = "}";
        return value;
    }
    }
    """
    equal_source = "".join((source[: len(source) // 2], source[len(source) // 2 :]))
    assert equal_source == source
    assert equal_source is not source

    finders = (
        preprocessor._find_comment_and_literal_spans,
        preprocessor._find_lexical_brace_scopes,
        preprocessor._find_template_declaration_spans,
        preprocessor._find_namespace_spans,
    )
    for finder in finders:
        first = finder(source)
        assert finder(equal_source) is first

    assert scan_counts == {name: 1 for name in scan_names}

    # Short sources are fragments and use the fragment tier's bound.
    for index in range(FRAGMENT_CACHE_LIMIT + 2):
        preprocessor._find_namespace_spans(
            f"namespace generated_{index} {{ int value_{index}; }}"
        )

    assert len(preprocessor._source_analysis_cache) == FRAGMENT_CACHE_LIMIT
    assert source not in preprocessor._source_analysis_cache

    # Translation-unit-sized sources are bounded by SOURCE_ANALYSIS_CACHE_LIMIT.
    padding = " " * FRAGMENT_LENGTH_LIMIT
    for index in range(SOURCE_ANALYSIS_CACHE_LIMIT + 2):
        preprocessor._find_namespace_spans(
            f"namespace unit_{index} {{ int value_{index}; }}{padding}"
        )

    assert (
        len(preprocessor._source_analysis_cache)
        == FRAGMENT_CACHE_LIMIT + SOURCE_ANALYSIS_CACHE_LIMIT
    )
    assert (
        f"namespace unit_0 {{ int value_0; }}{padding}"
        not in preprocessor._source_analysis_cache
    )


def test_alias_free_struct_families_skip_detailed_scope_scans(monkeypatch):
    preprocessor = MetalPreprocessor()
    scan_counts = {"comments": 0, "scopes": 0}
    original_comment_scan = preprocessor._scan_comment_and_literal_spans
    original_scope_scan = preprocessor._scan_lexical_brace_scopes

    def counted_comment_scan(code):
        scan_counts["comments"] += 1
        return original_comment_scan(code)

    def counted_scope_scan(code):
        scan_counts["scopes"] += 1
        return original_scope_scan(code)

    monkeypatch.setattr(
        preprocessor,
        "_scan_comment_and_literal_spans",
        counted_comment_scan,
    )
    monkeypatch.setattr(
        preprocessor,
        "_scan_lexical_brace_scopes",
        counted_scope_scan,
    )
    source = "\n".join(
        [
            *(f"struct Plain{index} {{ float value; }};" for index in range(256)),
            "struct WithAlias { using scalar_t = float; scalar_t value; };",
        ]
    )

    definitions = preprocessor._find_concrete_struct_definitions(source)

    assert len(definitions) == 257
    with_alias = next(item for item in definitions if item.name == "WithAlias")
    assert with_alias.type_aliases == {"scalar_t": "float"}
    assert scan_counts == {"comments": 1, "scopes": 1}


def test_discovery_records_reuse_content_without_sharing_mutations(monkeypatch):
    preprocessor = MetalPreprocessor()
    source = """
    namespace example {
    template <typename T> struct Scalar { using type = T; };
    template <typename T> T identity(T value) { return value; }
    template [[host_name("identity_float")]] float identity<float>(float);
    float plain(float value) { return value; }
    }
    """
    equal_source = source.encode().decode()
    assert equal_source == source and equal_source is not source
    scans = (
        "_scan_template_functions",
        "_scan_non_template_function_definitions",
        "_scan_template_type_traits",
    )
    counts = dict.fromkeys(scans, 0)
    for name in scans:
        original = getattr(preprocessor, name)

        def counted(*args, _name=name, _original=original):
            counts[_name] += 1
            return _original(*args)

        monkeypatch.setattr(preprocessor, name, counted)

    templates = preprocessor._find_template_functions(source)
    assert len(templates) == 1 and templates[0].name == "identity"
    templates[0].materializations.append("unrelated")
    templates[0].template_parameters.append("Unexpected")
    templates[0].template_type_traits["example::Scalar"]["parameters"].clear()
    instantiations = preprocessor._find_project_template_instantiations(source)
    assert len(instantiations) == 1
    instantiations[0].template_arguments.append("Unexpected")
    excluded = preprocessor._find_template_declaration_spans(source)
    definitions = preprocessor._find_non_template_function_definitions(source, excluded)
    assert [item.name for item in definitions] == ["plain"]
    definitions.clear()
    traits = preprocessor._find_template_type_traits(source)
    traits["example::Scalar"]["parameters"].clear()

    fresh_templates = preprocessor._find_template_functions(equal_source)
    assert fresh_templates[0].materializations == []
    assert fresh_templates[0].template_parameters == ["T"]
    assert fresh_templates[0].template_type_traits["example::Scalar"]["parameters"] == [
        "T"
    ]
    fresh_instantiations = preprocessor._find_project_template_instantiations(
        equal_source
    )
    assert fresh_instantiations[0].template_arguments == ["float"]
    assert [
        item.name
        for item in preprocessor._find_non_template_function_definitions(
            equal_source, list(excluded)
        )
    ] == ["plain"]
    assert preprocessor._find_template_type_traits(equal_source)["example::Scalar"][
        "parameters"
    ] == ["T"]
    assert counts == dict.fromkeys(scans, 1)


@pytest.mark.parametrize(
    "finder,scanner,args",
    [
        ("_find_template_functions", "_scan_template_functions", ()),
        (
            "_find_non_template_function_definitions",
            "_scan_non_template_function_definitions",
            ([],),
        ),
        ("_find_template_type_traits", "_scan_template_type_traits", ()),
    ],
)
def test_discovery_caches_empty_results_and_changed_source(
    monkeypatch, finder, scanner, args
):
    preprocessor = MetalPreprocessor()
    scans = []
    original = getattr(preprocessor, scanner)

    def counted(code, *other):
        scans.append(code)
        return original(code, *other)

    monkeypatch.setattr(preprocessor, scanner, counted)
    find = getattr(preprocessor, finder)
    assert not find("int x;", *args)
    assert not find("int x;", *args)
    assert not find("int y;", *args)
    assert scans == ["int x;", "int y;"]


def test_function_discovery_keys_every_excluded_span_and_bounds_retention():
    preprocessor = MetalPreprocessor()
    source = "float first() { return 1; } float second() { return 2; }"
    second = source.index("float second")
    spans = [(-2, -1), (0, second), (len(source), len(source) + 1)]
    assert [
        item.name
        for item in preprocessor._find_non_template_function_definitions(source, spans)
    ] == ["second"]
    spans[1] = (second, len(source))
    assert [
        item.name
        for item in preprocessor._find_non_template_function_definitions(source, spans)
    ] == ["first"]
    for offset in range(SOURCE_ANALYSIS_CACHE_LIMIT + 2):
        preprocessor._find_non_template_function_definitions(source, [(0, offset)])
    cache = preprocessor._source_analysis(source).function_definitions
    assert len(cache) == SOURCE_ANALYSIS_CACHE_LIMIT
    assert ((0, 0),) not in cache


def test_type_trait_discovery_keys_namespace_content_and_bounds_retention():
    preprocessor = MetalPreprocessor()
    source = "template <typename T> struct Scalar { using type = T; };"
    spans = [(0, len(source), "first")]
    assert "first::Scalar" in preprocessor._find_template_type_traits(source, spans)
    spans[0] = (0, len(source), "second")
    assert "second::Scalar" in preprocessor._find_template_type_traits(source, spans)
    for index in range(SOURCE_ANALYSIS_CACHE_LIMIT + 2):
        preprocessor._find_template_type_traits(
            source, [(0, len(source), f"ns{index}")]
        )
    cache = preprocessor._source_analysis(source).template_type_traits
    assert len(cache) == SOURCE_ANALYSIS_CACHE_LIMIT
    assert ((0, len(source), "first"),) not in cache


def test_discovery_records_are_evicted_with_source_snapshots():
    preprocessor = MetalPreprocessor()
    first = "template <typename T> T identity(T x) { return x; }"
    preprocessor._find_template_functions(first)
    for index in range(FRAGMENT_CACHE_LIMIT + 2):
        preprocessor._find_template_functions(first + f"\nint value{index};")
    assert len(preprocessor._source_analysis_cache) == FRAGMENT_CACHE_LIMIT
    assert first not in preprocessor._source_analysis_cache


def test_entry_discovery_observes_new_struct_specializations():
    preprocessor = MetalPreprocessor()
    source = (
        "template <typename T> void consume(Box<T> value) {}\n"
        "template void consume(Box_float value);\n"
    )
    assert preprocessor._find_project_template_instantiations(source) == []
    preprocessor._materialized_struct_specializations["Box_float"] = (
        "Box",
        ("float",),
    )
    entries = preprocessor._find_project_template_instantiations(source)
    assert len(entries) == 1
    assert entries[0].template_arguments == ["float"]
    preprocessor._materialized_struct_specializations.clear()
    assert preprocessor._find_project_template_instantiations(source) == []


@pytest.mark.parametrize("entry_discovery", [False, True])
def test_preprocessing_resets_discovery_records(entry_discovery):
    preprocessor = MetalPreprocessor()
    source = "template <typename T> T identity(T x) { return x; }"
    preprocessor._find_template_functions(source)
    assert source in preprocessor._source_analysis_cache
    if entry_discovery:
        preprocessor.preprocess_for_entry_discovery("float value;")
    else:
        preprocessor.preprocess("float value;")
    assert source not in preprocessor._source_analysis_cache


def test_preprocessor_conditional_expansion():
    code = """
    #define ENABLED 1
    #if ENABLED
    int only_enabled = 1;
    #else
    int only_disabled = ;
    #endif
    """

    values = token_values(code)

    assert "only_enabled" in values
    assert "only_disabled" not in values


def test_preprocessor_function_like_macro_expansion():
    code = """
    #define MAKE_FLOAT2(a, b) float2((a), (b))
    float2 value = MAKE_FLOAT2(1.0, 2.0);
    """

    values = token_values(code)

    assert "MAKE_FLOAT2" not in values
    assert "float2" in values
    assert "1.0" in values
    assert "2.0" in values


def test_preprocessor_materializes_mlx_instantiate_kernel_macros():
    code = """
    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    #define instantiate_arange(name, itype, offset) \\
        instantiate_kernel("arange" #name, arange, itype, offset)

    template <typename T, int Offset>
    [[kernel]] void arange(
        device T* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
        out[gid] = T(gid + Offset);
    }

    instantiate_arange(float32, float, 7)
    instantiate_arange(float16, half, 3)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "template <typename T" not in output
    assert "instantiate_kernel" not in output
    assert '[[host_name("arangefloat32")]]' in output
    assert "void arangefloat32(" in output
    assert "device float* out" in output
    assert "out[gid] = float(gid + 7);" in output
    assert '[[host_name("arangefloat16")]]' in output
    assert "void arangefloat16(" in output
    assert "device half* out" in output
    assert "out[gid] = half(gid + 3);" in output


def test_preprocessor_materializes_multiline_project_instantiation_macro():
    code = """
    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    #define instantiate_copy(name, type) \\
        instantiate_kernel("copy_" #name, copy, type)

    template <typename T>
    [[kernel]] void copy(
        device const T* src [[buffer(0)]],
        device T* dst [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
        dst[gid] = src[gid];
    }

    instantiate_copy(
        float32,
        float)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "instantiate_copy" not in output
    assert "instantiate_kernel" not in output
    assert "template <typename T>" not in output
    assert '[[host_name("copy_float32")]]' in output
    assert "void copy_float32(" in output
    assert "device const float* src" in output
    assert "device float* dst" in output


def test_preprocessor_materializes_mlx_instantiations_with_template_defaults():
    code = """
    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    #define instantiate_rope(name, type, idx_type) \\
        instantiate_kernel("rope_" #name, rope, type, idx_type)

    template <typename T, typename IdxT, int N = 4>
    [[kernel]] void rope(
        device const T* src [[buffer(0)]],
        device T* dst [[buffer(1)]],
        device const IdxT* positions [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
        IdxT pos = positions[gid];
        dst[gid] = src[pos] + T(N);
    }

    instantiate_rope(float32, float, uint)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "template <typename T" not in output
    assert "instantiate_kernel" not in output
    assert '[[host_name("rope_float32")]]' in output
    assert "void rope_float32(" in output
    assert "device const float* src" in output
    assert "device const uint* positions" in output
    assert "uint pos = positions[gid];" in output
    assert "dst[gid] = src[pos] + float(4);" in output


def test_preprocessor_materializes_struct_template_trait_defaults():
    code = """
    template <typename U>
    struct DefaultAccT {
        using type = float;
    };

    template <>
    struct DefaultAccT<complex64_t> {
        using type = complex64_t;
    };

    template <
        typename T,
        const bool kDoAxpby, /* Do out = alpha * out + beta * bias */
        typename AccT = typename DefaultAccT<T>::type>
    struct Kernel {
        using acc_type = AccT;

        static void run(threadgroup AccT* shared) {
            thread AccT values[4];
            values[0] = AccT(0);
            shared[0] = values[0];
        }
    };

    Kernel<half, false> half_kernel;
    Kernel<complex64_t, true> complex_kernel;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Kernel_half_false" in output
    assert "using acc_type = float;" in output
    assert "void Kernel_half_false__run(threadgroup float* shared)" in output
    assert "thread float values[4];" in output
    assert "struct Kernel_complex64_t_true" in output
    assert "using acc_type = complex64_t;" in output
    assert (
        "void Kernel_complex64_t_true__run(threadgroup complex64_t* shared)" in output
    )


def test_preprocessor_template_parameter_comments_preserve_declarations():
    parameter_text = """
        typename T,
        // The following type controls output.
        typename U /* descriptive prose ... */,
        typename V = float
    """

    parameters = MetalPreprocessor()._parse_template_parameter_list(parameter_text)

    assert [parameter.name for parameter in parameters] == ["T", "U", "V"]
    assert [parameter.is_variadic for parameter in parameters] == [False] * 3
    assert [parameter.default for parameter in parameters] == [None, None, "float"]


def test_preprocessor_resolves_namespace_qualified_template_traits():
    code = """
    namespace A {
    template <typename T>
    struct Trait { using type = float; };
    }

    namespace B {
    template <typename T>
    struct Trait { using type = int; };
    }
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename A::Trait<half>::type", traits
        )
        == "float"
    )
    assert (
        preprocessor._resolve_template_type_trait(
            "typename B::Trait<half>::type", traits
        )
        == "int"
    )
    assert (
        preprocessor._resolve_template_type_trait(
            "typename Trait<half>::type", traits, "A"
        )
        == "float"
    )


def test_preprocessor_resolves_global_trait_in_commented_namespace_declaration():
    code = """
    namespace /* before name */ A /* before body */ {
    template <typename T>
    struct Trait { using type = float; };
    }
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename ::A::Trait<half>::type", traits
        )
        == "float"
    )


def test_preprocessor_resolves_partial_template_trait_specialization():
    code = """
    template <typename T>
    struct Trait { using type = int; };

    template <typename T>
    struct Trait<T*> { using type = T; };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename Trait<float*>::type", traits
        )
        == "float"
    )
    assert (
        preprocessor._resolve_template_type_trait("typename Trait<float>::type", traits)
        == "int"
    )


def test_preprocessor_matches_boolean_trait_specialization_with_folded_literal():
    code = """
    template <bool Select, typename A, typename B>
    struct ConditionalType { using type = B; };

    template <typename A, typename B>
    struct ConditionalType<true, A, B> { using type = A; };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename ConditionalType<1, uint, uchar>::type",
            traits,
        )
        == "uint"
    )
    assert (
        preprocessor._resolve_template_type_trait(
            "typename ConditionalType<0, uint, uchar>::type",
            traits,
        )
        == "uchar"
    )


def test_preprocessor_prefers_more_specific_partial_template_trait_specialization():
    code = """
    template <typename T, typename U>
    struct Trait { using type = char; };

    template <typename T>
    struct Trait<T*, T*> { using type = float; };

    template <typename T, typename U>
    struct Trait<T*, U> { using type = int; };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename Trait<int*, int*>::type", traits
        )
        == "float"
    )


def test_preprocessor_resolves_relative_qualified_trait_in_enclosing_namespace():
    code = """
    namespace B {
    template <typename T>
    struct Trait { using type = int; };
    }

    namespace A {
    namespace B {
    template <typename T>
    struct Trait { using type = float; };
    }
    }
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename B::Trait<half>::type", traits, "A"
        )
        == "float"
    )


def test_preprocessor_preserves_comment_separated_template_default_arguments():
    parameter_text = """
        typename T,
        typename U = Pair /* note */ <T, float>,
        typename V = int
    """
    preprocessor = MetalPreprocessor()

    parameters = preprocessor._parse_template_parameter_list(parameter_text)

    assert [parameter.name for parameter in parameters] == ["T", "U", "V"]
    assert parameters[1].default == "Pair /* note */ <T, float>"
    assert parameters[2].default == "int"

    value_parameters = preprocessor._parse_template_parameter_list(
        "int N, bool enabled = N < 8, typename Result = float"
    )
    assert [parameter.name for parameter in value_parameters] == [
        "N",
        "enabled",
        "Result",
    ]
    assert value_parameters[1].default == "N < 8"


def test_preprocessor_does_not_fall_back_past_variadic_partial_trait():
    code = """
    template <typename T>
    struct Trait { using type = int; };

    template <typename... Ts>
    struct Trait<Pack<Ts...>> { using type = float; };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename Trait<Pack<half, float>>::type", traits
        )
        is None
    )
    assert (
        preprocessor._resolve_template_type_trait("typename Trait<float>::type", traits)
        == "int"
    )


def test_preprocessor_materializes_multiple_mlx_instantiations_from_one_macro():
    code = """
    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    #define instantiate_copy_pair(name, type) \\
        instantiate_kernel("s_copy" #name, copy_s, type, type, 1) \\
        instantiate_kernel("v_copy" #name, copy_v, type, type, 1)

    template <typename T, typename U, int N>
    [[kernel]] void copy_s(
        device const T* src [[buffer(0)]],
        device U* dst [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
        dst[gid] = U(src[0] + N);
    }

    template <typename T, typename U, int N>
    [[kernel]] void copy_v(
        device const T* src [[buffer(0)]],
        device U* dst [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
        dst[gid] = U(src[gid] + N);
    }

    instantiate_copy_pair(float32, float)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "instantiate_kernel" not in output
    assert '[[host_name("s_copyfloat32")]]' in output
    assert "void s_copyfloat32(" in output
    assert "device const float* src" in output
    assert "dst[gid] = float(src[0] + 1);" in output
    assert '[[host_name("v_copyfloat32")]]' in output
    assert "void v_copyfloat32(" in output
    assert "dst[gid] = float(src[gid] + 1);" in output


def test_preprocessor_materializes_mlx_decltype_instantiation_entries():
    code = """
    template <typename T>
    [[kernel]] void arange(
        device T* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
        out[gid] = T(gid);
    }

    template [[host_name("arangefloat32")]] [[kernel]]
    decltype(arange<float>) arange<float>;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "decltype(arange<float>)" not in output
    assert '[[host_name("arangefloat32")]]' in output
    assert "void arangefloat32(" in output
    assert "device float* out" in output
    assert "out[gid] = float(gid);" in output


def test_preprocessor_materializes_decltype_instantiation_with_joined_host_name():
    code = """
    template <typename T>
    [[kernel]] void arange(
        device T* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
        out[gid] = T(gid);
    }

    template [[host_name("arange" "uint32")]] [[kernel]]
    decltype(arange<uint>) arange<uint>;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "decltype(arange<uint>)" not in output
    assert '[[host_name("arangeuint32")]]' in output
    assert "void arangeuint32(" in output
    assert "device uint* out" in output
    assert "out[gid] = uint(gid);" in output


def test_preprocessor_materializes_signature_only_template_instantiation_entries():
    code = """
    template <int N>
    struct ConvParams {
        int shape[N];
    };

    template <typename T, int N>
    [[kernel]] void naive_unfold_Nd(
        const device T* in [[buffer(0)]],
        device T* out [[buffer(1)]],
        const constant ConvParams<N>* params [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
        out[gid] = in[gid] + T(N + params->shape[0]);
    }

    template <typename T, int N>
    [[kernel]] void naive_unfold_transpose_Nd(
        const device T* in [[buffer(0)]],
        device T* out [[buffer(1)]],
        const constant ConvParams<N>* params [[buffer(2)]],
        uint gid [[thread_position_in_grid]]) {
        out[gid] = in[gid] - T(N + params->shape[0]);
    }

    #define instantiate_naive_unfold_nd(name, itype, n) \\
        template [[host_name("naive_unfold_nd_" #name "_" #n)]] [[kernel]] void \\
        naive_unfold_Nd( \\
            const device itype* in [[buffer(0)]], \\
            device itype* out [[buffer(1)]], \\
            const constant ConvParams<n>* params [[buffer(2)]], \\
            uint gid [[thread_position_in_grid]]); \\
        template [[host_name("naive_unfold_transpose_nd_" #name "_" #n)]] [[kernel]] void \\
        naive_unfold_transpose_Nd( \\
            const device itype* in [[buffer(0)]], \\
            device itype* out [[buffer(1)]], \\
            const constant ConvParams<n>* params [[buffer(2)]], \\
            uint gid [[thread_position_in_grid]]);

    instantiate_naive_unfold_nd(float32, float, 2) instantiate_naive_unfold_nd(float16, half, 3)
    """

    output = MetalPreprocessor().preprocess(code)

    assert '[[host_name("naive_unfold_nd_float32_2")]]' in output
    assert "void naive_unfold_nd_float32_2(" in output
    assert "const device float* in" in output
    assert "device float* out" in output
    assert "const constant ConvParams_2* params" in output
    assert "out[gid] = in[gid] + float(2 + params->shape[0]);" in output
    assert '[[host_name("naive_unfold_transpose_nd_float32_2")]]' in output
    assert "void naive_unfold_transpose_nd_float32_2(" in output
    assert "out[gid] = in[gid] - float(2 + params->shape[0]);" in output
    assert '[[host_name("naive_unfold_nd_float16_3")]]' in output
    assert "void naive_unfold_nd_float16_3(" in output
    assert "const device half* in" in output
    assert "const constant ConvParams_3* params" in output
    assert '[[host_name("naive_unfold_transpose_nd_float16_3")]]' in output
    assert "void naive_unfold_transpose_nd_float16_3(" in output
    assert "template [[host_name" not in output
    assert "naive_unfold_Nd(" not in output
    assert "naive_unfold_transpose_Nd(" not in output
    assert "ConvParams<n>" not in output
    # The ConvParams<N> struct template referenced by the kernel signatures is
    # materialized into concrete structs, with no residual instantiations left.
    assert "struct ConvParams_2 {" in output
    assert "int shape[2];" in output
    assert "struct ConvParams_3 {" in output
    assert "int shape[3];" in output
    assert "ConvParams<2>" not in output
    assert "ConvParams<3>" not in output


def test_preprocessor_materialized_numeric_specialization_preserves_member_names():
    code = """
    struct PackedScale {
        uint8_t bits;
    };

    template <typename T, const int group_size, const int bits>
    [[kernel]] void nvfp4_quantize(
        const device T* in [[buffer(0)]],
        device uint8_t* out [[buffer(1)]]) {
        PackedScale s;
        T sample = in[0];
        uint8_t q_scale = s.bits;
        uint8_t output = q_scale + bits;
        out[0] = output;
    }

    template [[host_name("nvfp4_quantize_float_gs_16_b_4")]] [[kernel]]
    decltype(nvfp4_quantize<float, 16, 4>) nvfp4_quantize<float, 16, 4>;
    """

    output = MetalPreprocessor().preprocess(code)
    ast = MetalParser(MetalLexer(output, preprocess=False).tokenize()).parse()

    assert "decltype(nvfp4_quantize<float, 16, 4>)" not in output
    assert "void nvfp4_quantize_float_gs_16_b_4(" in output
    assert "const device float* in" in output
    assert "float sample = in[0];" in output
    assert "uint8_t q_scale = s.bits;" in output
    assert "uint8_t q_scale = s.4;" not in output
    assert "uint8_t output = q_scale + 4;" in output
    assert [function.name for function in ast.functions] == [
        "nvfp4_quantize_float_gs_16_b_4"
    ]


def test_preprocessor_materialized_type_substitution_ignores_comment_punctuation():
    code = """
    template <typename IdxT>
    [[kernel]] void gather(
        device IdxT* out [[buffer(0)]],
        uint tid [[thread_position_in_grid]]) {
      // Compute one source index for this thread.
      IdxT first = IdxT(tid);

      // Split member-style formatting remains a member access despite comments.
      IdxT second = first;
      out[0] = first + second;
    }

    template [[host_name("gather_int")]] [[kernel]]
    decltype(gather<int>) gather<int>;
    """
    preprocessor = MetalPreprocessor()

    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )

    assert "int first = int(tid);" in materialized
    assert "int second = first;" in materialized
    assert "IdxT first" not in materialized
    assert "IdxT second" not in materialized
    commented_member = "holder. // retain this member.\n value"
    assert (
        preprocessor._replace_identifiers(commented_member, {"value": "int"})
        == commented_member
    )


def test_preprocessor_removes_proven_static_assertion_after_specialization():
    code = """
    inline int checked_simd_size() {
        constexpr int simd_size = 32;
        static_assert(simd_size == 32, "Expected a 32-lane simdgroup.");
        return simd_size;
    }

    template <typename T, const int group_size>
    [[kernel]] void quantize(
        const device T* in [[buffer(0)]],
        device T* out [[buffer(1)]]) {
        constexpr int simd_size = 32;
        static_assert(
            group_size % simd_size == 0,
            "Group size must be divisible by simd size.");
        out[0] = in[0];
    }

    template [[host_name("quantize_float_gs_32")]] [[kernel]]
    decltype(quantize<float, 32>) quantize<float, 32>;
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "int checked_simd_size()" in output
    assert "void quantize_float_gs_32(" in output
    assert "static_assert" not in output
    assert "constexpr int simd_size = 32;" in output


def test_preprocessor_folds_concrete_type_trait_values_before_assertions():
    code = """
    struct Payload {
        int value;
    };
    struct PayloadTraits {
        using type = Payload;
    };
    using PayloadAlias = Payload;
    using ConstPayload = const PayloadAlias;
    using PayloadPointer = device PayloadAlias*;

    kernel void checked_traits(device int* out [[buffer(0)]]) {
        constexpr bool same = metal::is_same_v<PayloadAlias, Payload>;
        constexpr bool different = metal::is_same<PayloadAlias, int>::value;
        constexpr bool integral = is_integral_v<uint>;
        constexpr bool floating = metal::is_floating_point<float>::value;
        constexpr bool signed_value = metal::is_signed_v<int>;
        constexpr bool unsigned_value = metal::is_unsigned<uint>::value;
        constexpr bool const_value = metal::is_const_v<ConstPayload>;
        constexpr bool pointer_value = metal::is_pointer<PayloadPointer>::value;
        constexpr bool qualified = metal::is_same_v<
            typename PayloadTraits::type, PayloadAlias>;
        static_assert(
            same && !different && integral && floating && signed_value &&
            unsigned_value && const_value && pointer_value && qualified);
        out[0] = same ? 1 : 0;
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._fail_closed_static_assertions = True

    output = preprocessor._evaluate_static_assertions(code)

    assert "static_assert" not in output
    assert "is_same" not in output
    assert "is_integral" not in output
    assert "is_floating_point" not in output
    assert "is_signed" not in output
    assert "is_unsigned" not in output
    assert "is_const" not in output
    assert "is_pointer" not in output
    assert "constexpr bool same = true;" in output
    assert "constexpr bool different = false;" in output


def test_preprocessor_folds_type_traits_with_lexically_shadowed_aliases():
    code = """
    using Scalar = int;

    kernel void alias_traits(device int* out [[buffer(0)]]) {
        constexpr bool outer_integral = metal::is_integral_v<Scalar>;
        {
            using Scalar = float;
            constexpr bool inner_floating = metal::is_floating_point_v<Scalar>;
            out[0] = inner_floating ? 1 : 0;
        }
        out[1] = outer_integral ? 1 : 0;
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._fail_closed_static_assertions = True

    output = preprocessor._evaluate_static_assertions(code)

    assert "constexpr bool outer_integral = true;" in output
    assert "constexpr bool inner_floating = true;" in output
    assert "is_integral_v" not in output
    assert "is_floating_point_v" not in output


def test_preprocessor_folds_type_trait_through_qualified_member_alias():
    code = """
    struct FFTIOTypeTraits_float2_float2 {
        using scalar_T = float2;
    };

    kernel void qualified_alias_trait(device int* out [[buffer(0)]]) {
        using scalar_T = typename FFTIOTypeTraits_float2_float2::scalar_T;
        constexpr bool matches = metal::is_same_v<scalar_T, float2>;
        out[0] = matches ? 1 : 0;
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._fail_closed_static_assertions = True

    output = preprocessor._evaluate_static_assertions(code)

    assert "constexpr bool matches = true;" in output
    assert "is_same_v" not in output


def test_preprocessor_keeps_residual_template_type_traits_unmaterialized():
    code = """
    template <typename T>
    bool trait_value() {
        return metal::is_same_v<T, int>;
    }

    kernel void concrete_trait(device int* out [[buffer(0)]]) {
        out[0] = metal::is_same_v<int, int> ? 1 : 0;
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._fail_closed_static_assertions = True

    output = preprocessor._evaluate_static_assertions(code)

    assert "return metal::is_same_v<T, int>;" in output
    assert "out[0] = true ? 1 : 0;" in output


def test_preprocessor_reports_unresolved_concrete_type_trait():
    code = """
    kernel void unresolved_trait(device int* out [[buffer(0)]]) {
        constexpr bool matches = metal::is_same_v<MissingType, int>;
        out[0] = matches ? 1 : 0;
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._fail_closed_static_assertions = True

    with pytest.raises(MetalTypeTraitError) as exc_info:
        preprocessor._evaluate_static_assertions(code)

    error = exc_info.value
    assert error.project_diagnostic_code == (
        "project.translate.metal-type-trait-unresolved"
    )
    assert error.trait == "is_same"
    assert error.operands == ("MissingType", "int")
    assert error.resolved_operands == ("MissingType", "int")
    assert error.reason == "operand-unresolved"
    assert error.owner == "unresolved_trait"


def test_preprocessor_skips_constexpr_index_for_concrete_static_assertion(
    monkeypatch,
):
    code = """
    kernel void checked_width(device int* out [[buffer(0)]]) {
        constexpr int width = 32;
        static_assert(width == 32);
        out[0] = width;
    }
    """
    preprocessor = MetalPreprocessor()

    def unexpected_index(_code):
        pytest.fail("concrete static assertions must not build the constexpr index")

    monkeypatch.setattr(
        preprocessor,
        "_static_constexpr_function_index",
        unexpected_index,
    )
    output = preprocessor._evaluate_static_assertions(code)

    assert "static_assert" not in output
    assert "constexpr int width = 32;" in output


def test_preprocessor_builds_constexpr_index_for_helper_static_assertion(
    monkeypatch,
):
    code = """
    template <int Word, int Bits>
    constexpr int get_pack_factor() {
        return Word / Bits;
    }

    kernel void checked_pack(device int* out [[buffer(0)]]) {
        constexpr int reads = get_pack_factor<8, 4>();
        static_assert(reads * get_pack_factor<8, 4>() == 4);
        out[0] = reads;
    }
    """
    preprocessor = MetalPreprocessor()
    original_index = preprocessor._static_constexpr_function_index
    indexed_sources = []

    def tracked_index(source):
        indexed_sources.append(source)
        return original_index(source)

    monkeypatch.setattr(
        preprocessor,
        "_static_constexpr_function_index",
        tracked_index,
    )
    output = preprocessor._evaluate_static_assertions(code)

    assert "static_assert" not in output
    assert indexed_sources == [code]


def test_preprocessor_resolves_specialized_constexpr_static_assert_dependencies():
    code = """
    template <int Word, int Bits>
    constexpr int get_pack_factor() {
        constexpr int factor = Word / Bits;
        return factor;
    }

    template <int GroupSize, int Bits>
    [[kernel]] void checked_pack(
        device int* out [[buffer(0)]]) {
        constexpr int reads =
            GroupSize / (get_pack_factor<8, Bits>() * 4);
        static_assert(
            reads * get_pack_factor<8, Bits>() <= GroupSize,
            "Pack reads must fit the group.");
        out[0] = reads;
    }

    template [[host_name("checked_pack_16_4")]] [[kernel]]
    decltype(checked_pack<16, 4>) checked_pack<16, 4>;
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "void checked_pack_16_4(" in output
    assert "static_assert" not in output
    assert "constexpr int reads" in output


def test_preprocessor_caches_nested_constexpr_assert_helpers_per_specialization():
    code = """
    template <int Bits>
    constexpr int pack_factor() {
        return 32 / Bits;
    }

    template <int Bits>
    constexpr int doubled_pack_factor() {
        constexpr int factor = pack_factor<Bits>();
        return factor * 2;
    }

    template <int Bits>
    [[kernel]] void checked_nested_helper(
        device int* out [[buffer(0)]]) {
        constexpr int expected = Bits == 4 ? 16 : 8;
        static_assert(doubled_pack_factor<Bits>() == expected);
        static_assert(doubled_pack_factor<Bits>() == expected);
        out[0] = expected;
    }

    template [[host_name("checked_nested_helper_4")]] [[kernel]]
    decltype(checked_nested_helper<4>) checked_nested_helper<4>;
    template [[host_name("checked_nested_helper_8")]] [[kernel]]
    decltype(checked_nested_helper<8>) checked_nested_helper<8>;
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "void checked_nested_helper_4(" in output
    assert "void checked_nested_helper_8(" in output
    assert "static_assert" not in output
    assert set(preprocessor._static_constexpr_helper_values.values()) == {
        "4",
        "8",
        "16",
    }
    assert len(preprocessor._static_constexpr_helper_values) == 4


def test_preprocessor_constexpr_assert_helper_respects_local_shadowing():
    code = """
    template <int Bits>
    constexpr int pack_factor() {
        return 32 / Bits;
    }

    kernel void shadowed_assertion(
        device int* out [[buffer(0)]],
        int runtime_bits [[threads_per_grid]]) {
        constexpr int Bits = 4;
        {
            int Bits = runtime_bits;
            static_assert(pack_factor<Bits>() == 8);
            out[0] = Bits;
        }
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "condition-unresolved"
    assert error.unresolved_dependencies == ("Bits", "pack_factor")


def test_preprocessor_rejects_false_specialized_constexpr_helper_assertion():
    code = """
    template <int Word, int Bits>
    constexpr int pack_factor() {
        return Word / Bits;
    }

    template <int Reads>
    [[kernel]] void rejected_pack(
        device int* out [[buffer(0)]]) {
        static_assert(Reads * pack_factor<8, 4>() <= 16);
        out[0] = Reads;
    }

    template [[host_name("rejected_pack_9")]] [[kernel]]
    decltype(rejected_pack<9>) rejected_pack<9>;
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "assertion-failed"
    assert error.resolved_expression == "9 * 2 <= 16"
    assert error.unresolved_dependencies == ()


@pytest.mark.parametrize(
    ("helper", "helper_name"),
    (
        (
            """
            template <int Value>
            constexpr int recursive_value() {
                return recursive_value<Value>();
            }
            """,
            "recursive_value",
        ),
        (
            """
            template <int Value>
            constexpr int runtime_local_value() {
                int local = Value;
                return local;
            }
            """,
            "runtime_local_value",
        ),
    ),
)
def test_preprocessor_keeps_unresolved_constexpr_assert_helpers_fail_closed(
    helper,
    helper_name,
):
    code = helper + f"""
    kernel void unresolved_helper(device int* out [[buffer(0)]]) {{
        static_assert({helper_name}<4>() == 4);
        out[0] = 4;
    }}
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "condition-unresolved"
    assert error.unresolved_dependencies == (helper_name,)


def test_preprocessor_short_circuits_unsupported_constexpr_assert_helper():
    code = """
    template <int Value>
    constexpr int unsupported_value() {
        int local = Value;
        return local;
    }

    kernel void short_circuited_helper(device int* out [[buffer(0)]]) {
        static_assert(true || unsupported_value<4>() == 4);
        static_assert(false && unsupported_value<4>() == 4 || true);
        out[0] = 4;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "static_assert" not in output
    assert "kernel void short_circuited_helper" in output


@pytest.mark.parametrize(
    "type_text",
    (
        "Wrapper<int>",
        "const Wrapper<uint>",
        "metal::vec<int, 1>",
    ),
)
def test_preprocessor_constexpr_helpers_reject_integral_wrapper_types(type_text):
    assert MetalPreprocessor()._static_constexpr_integral_type(type_text) is None


def test_preprocessor_removes_proven_static_assertion_with_logical_chain():
    code = """
    kernel void supported_group_size(device float* out [[buffer(0)]]) {
        constexpr int group_size = 2;
        static_assert(
            group_size == 2 || group_size == 3 || group_size == 4 ||
                group_size == 5 || group_size == 6 || group_size == 8,
            "Unsupported group size.");
        out[0] = 0.0;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "static_assert" not in output
    assert "kernel void supported_group_size" in output


def test_preprocessor_removes_proven_static_assertion_for_concrete_struct_layout():
    code = """
    struct ScalarPair {
        float first;
        float second;
    };

    struct TaggedPair {
        uchar tag;
        ScalarPair value;
        half weights[2];
    };

    kernel void valid_layout(device float* out [[buffer(0)]]) {
        static_assert(sizeof(ScalarPair) == 8, "Unexpected pair layout.");
        static_assert(sizeof(TaggedPair) == 16, "Unexpected tagged layout.");
        out[0] = 1.0f;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "static_assert" not in output
    assert "struct ScalarPair" in output
    assert "struct TaggedPair" in output


def test_preprocessor_removes_proven_static_assertion_for_template_struct_layout():
    code = """
    template <typename T>
    struct Pair {
        T first;
        T second;
    };

    kernel void valid_template_layout(device half* out [[buffer(0)]]) {
        static_assert(sizeof(Pair<half>) == 4, "Unexpected pair layout.");
        out[0] = 1.0h;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "static_assert" not in output
    assert "template <typename T>" in output


def test_preprocessor_removes_proven_static_assertion_for_aliased_template_layout():
    code = """
    template <typename T>
    struct Pair {
        T first;
        T second;
    };

    using HalfPair = Pair<half>;

    kernel void valid_alias_layout(device half* out [[buffer(0)]]) {
        static_assert(sizeof(HalfPair) == 4, "Unexpected alias layout.");
        out[0] = 1.0h;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    output = preprocessor._lower_struct_member_functions(materialized)

    assert "static_assert" not in output
    assert "using HalfPair = Pair<half>;" in output


def test_preprocessor_keeps_pointer_template_layout_assertion_fail_closed():
    code = """
    template <typename T>
    struct PointerPair {
        device T* pointer;
        T value;
    };

    kernel void unresolved_template_layout(device half* out [[buffer(0)]]) {
        static_assert(
            sizeof(PointerPair<half>) == 16,
            "Pointer layout must remain unresolved.");
        out[0] = 1.0h;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "condition-unresolved"
    assert error.resolved_expression == "sizeof(PointerPair<half>) == 16"
    assert set(error.unresolved_dependencies) == {"PointerPair", "half"}


def _evaluate_aggregate_static_assertions(
    assertions,
    *,
    operator_body=(
        "return {a.real * b.real - a.imag * b.imag, "
        "a.real * b.imag + a.imag * b.real};"
    ),
    additional_operators="",
):
    code = f"""
    typedef bfloat bfloat16_t;

    template <typename T>
    struct Pair {{
        T real;
        T imag;

        constexpr Pair(T real, T imag) thread : real(real), imag(imag) {{}}
    }};

    template <typename T>
    constexpr Pair<T> operator*(Pair<T> a, Pair<T> b) {{
        {operator_body}
    }}

    {additional_operators}
    {assertions}
    """
    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_explicit_template_struct_instantiations(
        code
    )
    return preprocessor._evaluate_static_assertions(materialized)


def test_preprocessor_removes_proven_aggregate_constexpr_static_assertions():
    output = _evaluate_aggregate_static_assertions("""
        static_assert(
            (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
                -5.0h);
        static_assert(
            (Pair<bfloat16_t>{bfloat16_t(1.0f), bfloat16_t(2.0f)} *
             Pair<bfloat16_t>{bfloat16_t(3.0f), bfloat16_t(4.0f)}).real ==
                bfloat16_t(-5.0f));
        """)

    assert "static_assert" not in output
    assert "struct Pair_half" in output
    assert "struct Pair_bfloat16_t" in output


def test_preprocessor_removes_proven_unmaterialized_template_aggregate_assertion():
    code = """
    template <typename T>
    struct Pair {
        T real;
        T imag;

        constexpr Pair(T real, T imag) thread : real(real), imag(imag) {}
        constexpr Pair() thread : real(0), imag(0) {}

        template <typename U>
        constexpr Pair(U value) thread : real(static_cast<T>(value)), imag(0) {}
    };

    template <typename T>
    constexpr Pair<T> operator*(Pair<T> a, Pair<T> b) {
        return {
            a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real};
    }

    static_assert(
        (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
            -5.0h);
    """

    output = MetalPreprocessor()._evaluate_static_assertions(code)

    assert "static_assert" not in output
    assert "template <typename T>" in output
    assert "struct Pair" in output


@pytest.mark.parametrize(
    "code",
    [
        """
        template <typename T>
        class Pair {
        public:
            T real;
            T imag;
        };
        """,
        """
        struct Base {};
        template <typename T>
        struct Pair : Base {
            T real;
            T imag;
        };
        """,
        """
        template <typename T>
        struct Pair {
            T real;
            alignas(8) T imag;
        };
        """,
    ],
)
def test_preprocessor_keeps_unsafe_template_aggregate_evaluation_fail_closed(code):
    preprocessor = MetalPreprocessor()
    templates = [
        declaration
        for declaration in preprocessor._find_template_structs(code)
        if declaration.name == "Pair"
    ]

    assert len(templates) == 1
    assert (
        preprocessor._concrete_template_struct_for_static_evaluation(
            "Pair<half>",
            template_structs=templates,
            explicit_template_specializations=set(),
        )
        is None
    )


def test_preprocessor_keeps_template_union_aggregate_evaluation_fail_closed(
    monkeypatch,
):
    preprocessor = MetalPreprocessor()
    declaration = _MetalTemplateStruct(
        name="Pair",
        template_parameters=["T"],
        span=(0, 36),
        source="union Pair { T real; T imag; };",
    )

    def materialize_union(_template, _arguments, concrete_name):
        return f"union {concrete_name} {{ half real; half imag; }};"

    monkeypatch.setattr(
        preprocessor,
        "_materialize_template_struct_with_name",
        materialize_union,
    )

    assert (
        preprocessor._concrete_template_struct_for_static_evaluation(
            "Pair<half>",
            template_structs=[declaration],
            explicit_template_specializations=set(),
        )
        is None
    )


def test_preprocessor_keeps_specialized_template_aggregate_assertion_fail_closed():
    code = """
    template <typename T>
    struct Pair {
        T real;
        T imag;
        constexpr Pair(T real, T imag) thread : real(real), imag(imag) {}
    };

    template <>
    struct Pair<half> {
        half real;
        half imag;
        constexpr Pair(half real, half imag) thread : real(real), imag(imag) {}
    };

    template <typename T>
    constexpr Pair<T> operator*(Pair<T> a, Pair<T> b) {
        return {
            a.real * b.real - a.imag * b.imag,
            a.real * b.imag + a.imag * b.real};
    }

    static_assert(
        (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
            -5.0h);
    """

    with pytest.raises(MetalStaticAssertionError) as exc_info:
        MetalPreprocessor()._evaluate_static_assertions(code)

    assert exc_info.value.reason == "condition-unresolved"


def test_preprocessor_rejects_false_aggregate_constexpr_static_assertion():
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        _evaluate_aggregate_static_assertions("""
            static_assert(
                (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
                    -4.0h);
            """)

    error = exc_info.value
    assert error.reason == "assertion-failed"
    assert error.unresolved_dependencies == ()


def test_preprocessor_keeps_stateful_aggregate_constexpr_operator_unresolved():
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        _evaluate_aggregate_static_assertions(
            """
            static_assert(
                (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
                    -5.0h);
            """,
            operator_body="""
                T real = a.real * b.real - a.imag * b.imag;
                return {real, a.real * b.imag + a.imag * b.real};
            """,
        )

    assert exc_info.value.reason == "condition-unresolved"


def test_preprocessor_keeps_ambiguous_aggregate_constexpr_operator_unresolved():
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        _evaluate_aggregate_static_assertions(
            """
            static_assert(
                (Pair<half>{1.0h, 2.0h} * Pair<half>{3.0h, 4.0h}).real ==
                    -5.0h);
            """,
            additional_operators="""
                template <typename T, typename U>
                constexpr Pair<T> operator*(Pair<T> a, Pair<U> b) {
                    return {
                        a.real * b.real - a.imag * b.imag,
                        a.real * b.imag + a.imag * b.real};
                }
            """,
        )

    assert exc_info.value.reason == "condition-unresolved"


def test_preprocessor_rejects_false_static_assertion_for_padded_struct_layout():
    code = """
    struct PaddedValue {
        uchar tag;
        float3 value;
    };

    kernel void invalid_layout(device float* out [[buffer(0)]]) {
        static_assert(sizeof(PaddedValue) == 16, "Unexpected padded layout.");
        out[0] = 0.0f;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "assertion-failed"
    assert error.expression == "sizeof(PaddedValue) == 16"
    assert error.resolved_expression == "32 == 16"
    assert error.unresolved_dependencies == ()


@pytest.mark.parametrize(
    "declaration",
    (
        "device float* value;",
        "alignas(16) float value;",
    ),
)
def test_preprocessor_keeps_unsupported_struct_layout_assertions_fail_closed(
    declaration,
):
    code = f"""
    struct UnsupportedLayout {{
        {declaration}
    }};

    kernel void unresolved_layout(device float* out [[buffer(0)]]) {{
        static_assert(sizeof(UnsupportedLayout) == 8, "Layout must be known.");
        out[0] = 0.0f;
    }}
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "condition-unresolved"
    assert error.resolved_expression == "sizeof(UnsupportedLayout) == 8"
    assert error.unresolved_dependencies == ("UnsupportedLayout",)


@pytest.mark.parametrize(("size", "holds"), ((8, True), (4, False)))
def test_preprocessor_lays_out_struct_member_declarator_lists(size, holds):
    # ``float first, second;`` declares two members ([dcl.decl]/3), so the
    # struct is 8 bytes; the layout used to be unknown.
    code = f"""
    struct ListLayout {{
        float first, second;
    }};

    kernel void list_layout(device float* out [[buffer(0)]]) {{
        static_assert(sizeof(ListLayout) == {size}, "Layout must be known.");
        out[0] = 0.0f;
    }}
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    if holds:
        lowered = preprocessor._lower_struct_member_functions(materialized)
        assert "static_assert" not in lowered
        return
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)
    assert exc_info.value.reason == "assertion-failed"
    assert exc_info.value.resolved_expression == "8 == 4"


def test_preprocessor_rejects_false_static_assertion_with_source_context():
    code = """
    kernel void invalid_specialization(device float* out [[buffer(0)]]) {
        constexpr int group_size = 31;
        static_assert(
            group_size % 32 == 0,
            "Group size must be divisible by 32.");
        out[0] = 0.0;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.project_diagnostic_code == "project.translate.metal-static-assertion"
    assert error.missing_capabilities == ("compile-time.static-assertion",)
    assert error.reason == "assertion-failed"
    assert error.expression == "group_size % 32 == 0"
    assert error.resolved_expression == "31 % 32 == 0"
    assert error.assertion_message == "Group size must be divisible by 32."
    assert error.unresolved_dependencies == ()
    assert error.source_location["line"] == 4
    assert error.source_location["column"] == 9
    assert "evaluated to false" in str(error)
    assert "select specialization values" in error.suggested_action


def test_preprocessor_rejects_false_static_assertion_logical_chain():
    code = """
    kernel void unsupported_group_size(device float* out [[buffer(0)]]) {
        constexpr int group_size = 7;
        static_assert(
            group_size == 2 || group_size == 4 || group_size == 8,
            "Group size must be a supported tile width.");
        out[0] = 0.0;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.reason == "assertion-failed"
    assert error.resolved_expression == "7 == 2 || 7 == 4 || 7 == 8"
    assert error.assertion_message == "Group size must be a supported tile width."
    assert error.unresolved_dependencies == ()
    assert error.source_location["line"] == 4
    assert error.source_location["column"] == 9


def test_preprocessor_rejects_unresolved_static_assertion_with_dependencies():
    code = """
    kernel void unresolved_constraint(
        device float* out [[buffer(0)]],
        uint runtime_width [[threads_per_grid]]) {
        static_assert(
            runtime_width == 32,
            "Runtime width must be specialized.");
        out[0] = 0.0;
    }
    """

    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )
    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.project_diagnostic_code == "project.translate.metal-static-assertion"
    assert error.reason == "condition-unresolved"
    assert error.expression == "runtime_width == 32"
    assert error.resolved_expression == "runtime_width == 32"
    assert error.assertion_message == "Runtime width must be specialized."
    assert error.unresolved_dependencies == ("runtime_width",)
    assert error.source_location["line"] == 5
    assert error.source_location["column"] == 9
    assert "unresolved dependencies: runtime_width" in str(error)
    assert "constexpr integral values" in error.suggested_action


@pytest.mark.parametrize(
    ("expression", "expected"),
    (
        (
            "2 == 2 || 2 == 3 || 2 == 4 || 2 == 5 || 2 == 6 || 2 == 8",
            (True, 1),
        ),
        ("2 != 2 || 2 != 3", (True, 1)),
        ("2 != 2 && 3 != 3", (True, 0)),
        ("1 == 1 || 2 == 3 && 4 == 5", (True, 1)),
        ("(1 == 1 || 2 == 3) && 4 == 5", (True, 0)),
    ),
)
def test_preprocessor_folds_logical_comparison_chains(expression, expected):
    assert (
        MetalPreprocessor()._evaluate_static_integral_expression(expression) == expected
    )


@pytest.mark.parametrize(
    ("expression", "expected"),
    (
        ("true || runtime_width == 32", (True, 1)),
        ("false && runtime_width != 32", (True, 0)),
        ("false || runtime_width == 32", (False, None)),
        ("true && runtime_width != 32", (False, None)),
    ),
)
def test_preprocessor_short_circuits_unresolved_logical_operands(expression, expected):
    assert (
        MetalPreprocessor()._evaluate_static_integral_expression(expression) == expected
    )


@pytest.mark.parametrize(
    "assertion",
    (
        "static_assert(true)",
        "static_assert();",
    ),
)
def test_preprocessor_rejects_malformed_static_assertion(assertion):
    code = f"""
    kernel void malformed_assertion(device float* out [[buffer(0)]]) {{
        {assertion}
        out[0] = 0.0;
    }}
    """
    preprocessor = MetalPreprocessor()
    materialized = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
    )

    with pytest.raises(MetalStaticAssertionError) as exc_info:
        preprocessor._lower_struct_member_functions(materialized)

    error = exc_info.value
    assert error.project_diagnostic_code == "project.translate.metal-static-assertion"
    assert error.reason == "assertion-malformed"
    assert error.source_location["line"] == 3
    assert error.source_location["column"] == 9
    assert "well-formed static_assert" in error.suggested_action


def test_preprocessor_materializes_explicit_template_helper_calls():
    code = """
    template <typename T, typename IdxT, int Offset>
    T load_with_offset(device const T* src, IdxT index) {
        return src[index] + T(Offset);
    }

    kernel void copy(device const float* src [[buffer(0)]],
                     device float* dst [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
        dst[gid] = load_with_offset<float, uint, 7>(src, gid);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "load_with_offset<float, uint, 7>" not in output
    assert "load_with_offset_float_uint_7(src, gid)" in output
    assert "float load_with_offset_float_uint_7(" in output
    assert "device const float* src" in output
    assert "uint index" in output
    assert "return src[index] + float(7);" in output


def test_preprocessor_does_not_treat_function_pointer_aliases_as_functor_calls():
    code = """
    typedef void (im2col_t)(thread float*, int);
    typedef void (*RadixFunc)(thread float2*, thread float2*);
    using Transform = void (*)(thread float*, int);

    struct Helper {
      int value() { return 1; }
    };
    """

    output = MetalPreprocessor().preprocess(code)

    assert "typedef void (im2col_t)(thread float*, int);" in output
    assert "typedef void (*RadixFunc)(thread float2*, thread float2*);" in output
    assert "using Transform = void (*)(thread float*, int);" in output


def test_preprocessor_materializes_callable_non_type_template_arguments():
    preprocessor = MetalPreprocessor()

    assert (
        preprocessor._group_non_type_template_substitution("radix2<float>")
        == "radix2<float>"
    )
    assert (
        preprocessor._group_non_type_template_substitution(
            "::mlx::fft::radix2<metal::vec<float, 2>>"
        )
        == "::mlx::fft::radix2<metal::vec<float, 2>>"
    )
    # Dependent static members and compound defaults retain context-safe grouping
    # during textual source substitution, while materialization reports remove
    # only balanced outer parentheses from the standalone parameter value.
    assert (
        preprocessor._group_non_type_template_substitution(
            "WorkPerThread<metal::vec<float, 2>>::n"
        )
        == "(WorkPerThread<metal::vec<float, 2>>::n)"
    )
    assert (
        preprocessor._canonicalize_template_materialization_parameter(
            "((WorkPerThread<metal::vec<float, 2>>::n))"
        )
        == "WorkPerThread<metal::vec<float,2>>::n"
    )
    assert (
        preprocessor._group_non_type_template_substitution(
            "::mlx::traits::WorkPerThread<float>::template value<4>"
        )
        == "(::mlx::traits::WorkPerThread<float>::template value<4>)"
    )
    assert (
        preprocessor._canonicalize_template_materialization_parameter(
            "(::mlx::traits::WorkPerThread<float>::template value<4>)"
        )
        == "::mlx::traits::WorkPerThread<float>::template value<4>"
    )
    assert preprocessor._group_non_type_template_substitution("count / lanes") == (
        "(count / lanes)"
    )
    assert (
        preprocessor._group_non_type_template_substitution(
            "WorkPerThread<float>::n + offset"
        )
        == "(WorkPerThread<float>::n + offset)"
    )
    assert (
        preprocessor._canonicalize_template_materialization_parameter(
            "(WorkPerThread<float>::n + offset)"
        )
        == "WorkPerThread<float>::n + offset"
    )
    assert (
        preprocessor._canonicalize_template_materialization_parameter("(2*16)")
        == "2*16"
    )
    assert preprocessor._group_non_type_template_substitution("count > lanes") == (
        "(count > lanes)"
    )
    assert (
        preprocessor._group_non_type_template_substitution("radix2<float> + offset")
        == "(radix2<float> + offset)"
    )

    ungrouped_preprocessor = MetalPreprocessor(
        group_non_type_template_substitutions=False
    )
    assert (
        ungrouped_preprocessor._group_non_type_template_substitution("count / lanes")
        == "count / lanes"
    )
    assert (
        ungrouped_preprocessor._group_non_type_template_substitution(
            "WorkPerThread<float>::n + offset"
        )
        == "WorkPerThread<float>::n + offset"
    )
    with pytest.raises(
        ValueError,
        match="group_non_type_template_substitutions must be a boolean",
    ):
        MetalPreprocessor(group_non_type_template_substitutions="false")

    direct_code = """
    typedef void (*RadixFunc)(thread float2*, thread float2*);

    void radix2(thread float2* values, thread float2* scratch) {
        values[0] = scratch[0];
    }

    void radix4(thread float2* values, thread float2* scratch) {
        values[0] = scratch[0] + scratch[1];
    }

    template <int Radix, RadixFunc Function>
    void apply_radix(thread float2* values, thread float2* scratch) {
        Function(values, scratch);
    }

    kernel void fft(device float2* out [[buffer(0)]]) {
        float2 values[2];
        float2 scratch[2];
        apply_radix<2, radix2>(values, scratch);
        apply_radix<4, radix4>(values, scratch);
        out[0] = values[0];
    }
    """

    direct_output = preprocessor.preprocess(direct_code)

    assert "typedef void (*RadixFunc)(thread float2*, thread float2*);" in direct_output
    assert "apply_radix_2_radix2(values, scratch);" in direct_output
    assert "apply_radix_4_radix4(values, scratch);" in direct_output
    assert "void apply_radix_2_radix2(" in direct_output
    assert "radix2(values, scratch);" in direct_output
    assert "void apply_radix_4_radix4(" in direct_output
    assert "radix4(values, scratch);" in direct_output

    # Reduced from MLX FFT: an outer function specialization forwards a
    # templated radix function as a function-valued non-type argument.  The
    # resulting template-id must remain a visible call so the radix helper is
    # materialized in the next fixed-point pass.
    template_id_code = """
    template <typename T>
    using RadixFunc = void (*)(thread T*, thread T*);

    template <typename T>
    void radix2(thread T* values, thread T* scratch) {
        values[0] = scratch[0];
    }

    template <typename T, bool UseTwiddles, int Radix, RadixFunc<T> Function>
    void radix_butterfly(thread T* values, thread T* scratch) {
        Function(values, scratch);
    }

    template <typename T>
    void perform_fft(thread T* values, thread T* scratch) {
        radix_butterfly<T, false, 2, radix2<T>>(values, scratch);
    }

    kernel void fft(device float* out [[buffer(0)]]) {
        float values[2];
        float scratch[2];
        perform_fft<float>(values, scratch);
        out[0] = values[0];
    }
    """

    template_id_output = MetalPreprocessor().preprocess(template_id_code)

    assert "perform_fft_float(values, scratch);" in template_id_output
    assert (
        "radix_butterfly_float_false_2_radix2_float(values, scratch);"
        in template_id_output
    )
    assert "radix2_float(values, scratch);" in template_id_output
    assert "void radix2_float(" in template_id_output
    assert "(radix2<float>)(values, scratch);" not in template_id_output
    assert "radix2<float>" not in template_id_output


def test_preprocessor_materializes_helper_calls_from_local_alias_arguments():
    code = """
    template <typename T, typename U, int Count>
    U load_values(const device T* src, thread U* scratch) {
        scratch[0] = U(src[0]);
        return scratch[Count - 2];
    }

    template <typename U, int Count>
    U qdot(const thread U* scratch) {
        return scratch[Count - 2];
    }

    kernel void compute(
        const device float* src [[buffer(0)]],
        device float* dst [[buffer(1)]]) {
        using Scalar = float;
        typedef Scalar U;
        constexpr int Count = 2;
        thread U scratch[Count];
        U loaded = load_values<float, U, Count>(src, scratch);
        dst[0] = qdot<U, Count>(scratch) + loaded;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "load_values<float, U, Count>" not in output
    assert "qdot<U, Count>" not in output
    assert "load_values_float_float_2(src, scratch)" in output
    assert "qdot_float_2(scratch)" in output
    assert "float load_values_float_float_2(" in output
    assert "float qdot_float_2(" in output
    assert "thread float* scratch" in output
    assert "return scratch[2 - 2];" in output
    assert "load_values_float_U" not in output
    assert "qdot_U" not in output


def test_preprocessor_materializes_decltype_instantiations_over_the_helper_limit():
    declarations = "\n".join(
        f'template [[host_name("kernel" "{index}")]] [[kernel]] '
        f"decltype(arange<uint>) arange<uint>;"
        for index in range(4)
    )
    code = f"""
    template <typename T>
    [[kernel]] void arange(
        device T* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {{
        out[gid] = T(gid);
    }}

    {declarations}
    """

    output = MetalPreprocessor(max_template_specializations=3).preprocess(code)

    assert "decltype(arange<uint>)" not in output
    assert "template <typename T>" not in output
    for index in range(4):
        assert f"void kernel{index}(" in output


def test_preprocessor_materializes_only_selected_project_host_names():
    declarations = "\n".join(
        f'template [[host_name("kernel" "{index}")]] [[kernel]] '
        f"decltype(arange<uint>) arange<uint>;"
        for index in range(4)
    )
    code = f"""
    template <typename T>
    [[kernel]] void arange(
        device T* out [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {{
        out[gid] = T(gid);
    }}

    {declarations}
    """

    materialized = MetalPreprocessor()._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
        host_names={"kernel2"},
    )

    assert "decltype(arange<uint>)" not in materialized
    assert "template <typename T>" not in materialized
    assert "void kernel2(" in materialized
    for index in (0, 1, 3):
        assert f"void kernel{index}(" not in materialized


def test_preprocessor_materializes_nested_explicit_template_helper_calls():
    code = """
    template <typename T>
    T cast_value(float value) {
        return T(value);
    }

    template <typename T>
    T twice(float value) {
        return cast_value<T>(value) + cast_value<T>(value);
    }

    kernel void copy(device float* dst [[buffer(0)]]) {
        dst[0] = twice<float>(1.0);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "twice<float>" not in output
    assert "cast_value<float>" not in output
    assert "twice_float(1.0)" in output
    assert "float twice_float(float value)" in output
    assert "cast_value_float(value) + cast_value_float(value)" in output
    assert "float cast_value_float(float value)" in output


def test_preprocessor_materializes_nested_constexpr_non_type_template_argument():
    code = """
    template <int Bits, int Width = 8>
    inline constexpr short pack_factor() {
        return Width / Bits;
    }

    template <typename T, int Count>
    T value() {
        return T(Count);
    }

    kernel void launch(device float* out [[buffer(0)]]) {
        out[0] = value<float, (pack_factor<2>())>();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "value<float" not in output
    assert "pack_factor<2>()" not in output
    assert "value_float_4()" in output
    assert "float value_float_4()" in output
    assert "return float(4);" in output


@pytest.mark.parametrize(
    "helper_declarations, call",
    [
        pytest.param(
            """
            template <int Bits>
            inline constexpr short pack_factor() { return 8 / Bits; }
            template <int Bits>
            inline constexpr int pack_factor(int width = 8) {
                return width / Bits;
            }
            """,
            "pack_factor<2>()",
            id="overload-ambiguity",
        ),
        pytest.param(
            """
            template <int Bits>
            inline constexpr short pack_factor(int width) {
                return width / Bits;
            }
            """,
            "pack_factor<2>(width)",
            id="runtime-argument",
        ),
        pytest.param(
            """
            template <int Bits>
            inline constexpr short pack_factor() {
                return pack_factor<Bits>();
            }
            """,
            "pack_factor<2>()",
            id="recursive-helper",
        ),
    ],
)
def test_preprocessor_leaves_unproven_nested_constexpr_argument_unmaterialized(
    helper_declarations,
    call,
):
    code = f"""
    {helper_declarations}

    template <typename T, int Count>
    T value() {{
        return T(Count);
    }}

    kernel void launch(
        device float* out [[buffer(0)]],
        constant int& width [[buffer(1)]]) {{
        out[0] = value<float, {call}>();
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert f"value<float, {call}>()" in output
    assert "value_float" not in output


def test_preprocessor_does_not_import_later_nested_constexpr_declaration():
    code = """
    template <typename T, int Count>
    T value() {
        return T(Count);
    }

    kernel void launch(device float* out [[buffer(0)]]) {
        out[0] = value<float, pack_factor<2>()>();
    }

    template <int Bits>
    inline constexpr short pack_factor() {
        return 8 / Bits;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "value<float, pack_factor<2>()>()" in output
    assert "value_float" not in output


def test_preprocessor_preserves_operator_comparison_overloads():
    code = """
    struct complex64_t {
        float real;
        float imag;
    };

    template <typename T>
    T operator+(T lhs, T rhs) {
        return lhs + rhs;
    }

    constexpr bool operator>(complex64_t a, complex64_t b) {
        return a.real > b.real;
    }

    constexpr bool operator<=(complex64_t a, complex64_t b) {
        return operator>(b, a);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    # Concrete operators become the named helpers the code generator binds
    # `a <= b` to; the direct `operator>(b, a)` call names the `>` helper.
    assert (
        "inline bool crosstl_metal_operator_less_equal__complex64_t__complex64_t"
        "(complex64_t a, complex64_t b)"
    ) in output
    assert (
        "return crosstl_metal_operator_greater__complex64_t__complex64_t(b, a);"
        in output
    )
    assert "operator>(" not in output
    assert "operator<=(" not in output
    assert "operator_complex64_t_a_complex64_t_b" not in output


def test_preprocessor_materializes_only_reachable_explicit_template_helper_calls():
    code = """
    template <typename T>
    T cast_value(float value) {
        return T(value);
    }

    void write_value(device float* dst) {
        dst[0] = cast_value<float>(1.0);
    }

    void unused(device half* dst) {
        dst[0] = cast_value<half>(2.0);
    }

    kernel void copy(device float* dst [[buffer(0)]]) {
        write_value(dst);
    }
    """

    output = MetalPreprocessor(max_template_specializations=1).preprocess(code)

    assert "cast_value_float(1.0)" in output
    assert "float cast_value_float(float value)" in output
    assert "cast_value_half" not in output
    assert "cast_value<half>(2.0)" in output


def test_preprocessor_preserves_explicit_template_specialization_calls():
    code = """
    template <typename T>
    T convert_type(float value) {
        return T(value);
    }

    template <> uint convert_type<uint>(float value) {
        return uint(value + 1.0);
    }

    kernel void copy(device uint* dst [[buffer(0)]]) {
        dst[0] = convert_type<uint>(1.0);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "convert_type<uint>(1.0)" in output
    assert "convert_type_uint(1.0)" not in output
    assert "uint convert_type<uint>(float value)" in output
    assert "uint convert_type_uint(float value)" not in output


def test_preprocessor_parses_explicit_free_specialization_for_project_materialization():
    code = """
    template <typename T, typename U>
    T cast_to(U value) {
        return T(value);
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return (as_type<uint>(value) & 0x7FFFFFFF) != 0;
    }
    """
    preprocessor = MetalPreprocessor()

    specializations = preprocessor._find_explicit_template_function_specializations(
        code
    )

    specialization = specializations[("cast_to", ("bool", "float"), ("float",))]
    assert specialization["arguments"] == ("bool", "float")
    assert "0x7FFFFFFF" in specialization["source"]
    materialized = preprocessor._materialize_explicit_template_function_specialization(
        specialization,
        "cast_to_bool_float",
    )
    assert "bool cast_to_bool_float(float value)" in materialized
    assert "return (as_type<uint>(value) & 0x7FFFFFFF) != 0;" in materialized
    assert "template <>" not in materialized


def test_preprocessor_explicit_free_specialization_scan_ignores_comments_and_literals():
    code = r"""
    // template <> bool cast_to<bool, float>(float value) { return false; }
    constant char* description =
        "template <> bool cast_to<bool, float>(float value) { return false; }";

    template <typename U, typename T>
    U cast_to(T value) {
        return U(value);
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return value != 0.0f;
    }
    """

    specializations = (
        MetalPreprocessor()._find_explicit_template_function_specializations(code)
    )

    assert list(specializations) == [("cast_to", ("bool", "float"), ("float",))]
    assert "return value != 0.0f;" in next(iter(specializations.values()))["source"]


def test_preprocessor_explicit_free_specialization_scan_excludes_owned_scopes():
    code = """
    struct Box {
        template <typename U, typename T>
        static U cast_to(T value);
    };

    template <>
    bool Box::cast_to<bool, float>(float value) {
        return value > 1.0f;
    }

    namespace hidden {
    template <typename U, typename T>
    U cast_to(T value) {
        return U(value);
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return value < -1.0f;
    }
    }

    template <typename U, typename T>
    U cast_to(T value) {
        return U(value);
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return value != 0.0f;
    }
    """

    specializations = (
        MetalPreprocessor()._find_explicit_template_function_specializations(code)
    )

    assert list(specializations) == [("cast_to", ("bool", "float"), ("float",))]
    specialization = specializations[("cast_to", ("bool", "float"), ("float",))]
    assert specialization["parameterTypes"] == ("float",)
    assert "return value != 0.0f;" in specialization["source"]
    assert "Box::cast_to" not in specialization["source"]
    assert "value < -1.0f" not in specialization["source"]


def test_preprocessor_rejects_duplicate_explicit_free_specializations():
    code = """
    template <typename T, typename U>
    T cast_to(U value) {
        return T(value);
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return value != 0.0f;
    }

    template <>
    bool cast_to<bool, float>(float value) {
        return value > 0.0f;
    }
    """

    with pytest.raises(
        MetalTemplateSpecializationError,
        match="explicit free-function template specialization is defined more than once",
    ):
        MetalPreprocessor()._find_explicit_template_function_specializations(code)


def test_preprocessor_distinguishes_explicit_free_specialization_overloads():
    code = """
    template <typename T>
    T choose(T value) {
        return value;
    }

    template <typename T>
    T choose(device T* value) {
        return value[0];
    }

    template <>
    int choose<int>(int value) {
        return value + 10;
    }

    template <>
    int choose<int>(device int* value) {
        return value[0] + 20;
    }
    """

    specializations = (
        MetalPreprocessor()._find_explicit_template_function_specializations(code)
    )

    assert list(specializations) == [
        ("choose", ("int",), ("int",)),
        ("choose", ("int",), ("device int*",)),
    ]
    assert (
        "return value + 10;" in specializations[("choose", ("int",), ("int",))][
            "source"
        ]
    )
    assert (
        "return value[0] + 20;"
        in specializations[("choose", ("int",), ("device int*",))]["source"]
    )


def test_preprocessor_preserves_explicit_specialization_called_through_local_alias():
    code = """
    template <typename T>
    T convert_type(float value) {
        return T(value);
    }

    template <> uint convert_type<uint>(float value) {
        return uint(value + 1.0);
    }

    kernel void copy(device uint* dst [[buffer(0)]]) {
        using U = uint;
        dst[0] = convert_type<U>(1.0);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "convert_type<uint>(1.0)" in output
    assert "convert_type_uint(1.0)" not in output
    assert "uint convert_type<uint>(float value)" in output
    assert "uint convert_type_uint(float value)" not in output


def test_preprocessor_preserves_alias_equivalent_explicit_specialization_call():
    code = """
    typedef uint Word;

    template <typename T>
    T choose(T value) {
        return value;
    }

    template <>
    uint choose<Word>(Word value) {
        return value + 1u;
    }

    kernel void chosen(
        device uint* dst [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
        using LocalWord = uint;
        dst[gid] = choose<LocalWord>(gid);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "choose<uint>(gid)" in output
    assert "uint choose<uint>(uint value)" in output
    assert "choose_uint" not in output


@pytest.mark.parametrize("specialized_name", ["choose", "choose<>"])
def test_preprocessor_preserves_deduced_explicit_free_specialization(
    specialized_name,
):
    code = f"""
    template <typename T>
    T choose(T value) {{
        return value;
    }}

    template <>
    uint {specialized_name}(uint value) {{
        return value + 1u;
    }}

    kernel void chosen(device uint* dst [[buffer(0)]]) {{
        dst[0] = choose<uint>(0u);
    }}
    """
    preprocessor = MetalPreprocessor()

    specializations = preprocessor._find_explicit_template_function_specializations(
        code
    )
    output = preprocessor.preprocess(code)

    assert list(specializations) == [("choose", (), ("uint",))]
    specialization = specializations[("choose", (), ("uint",))]
    assert specialization["templateArgumentsExplicit"] is False
    assert "return value + 1u;" in specialization["source"]
    assert "choose<uint>(0u)" in output
    assert "choose_uint(0u)" not in output


def test_preprocessor_canonicalizes_namespace_qualified_type_aliases():
    code = """
    namespace types {
    using BaseWord = uint;
    using Word = BaseWord;
    void local_owner() { using LocalWord = uint; }
    struct Owner { using MemberWord = uint; };
    }

    ::types::Word value;
    """
    preprocessor = MetalPreprocessor()
    aliases = preprocessor._collect_local_type_alias_bindings(
        code,
        [(0, len(code))],
    )
    use_position = code.index("::types::Word")

    assert "types::BaseWord" in aliases
    assert "types::Word" in aliases
    assert "types::LocalWord" not in aliases
    assert "types::MemberWord" not in aliases
    assert (
        preprocessor._canonicalize_type_aliases_at(
            "::types::Word",
            aliases,
            use_position,
        )
        == "uint"
    )


def test_preprocessor_qualified_type_alias_resolution_obeys_declaration_order():
    code = """
    types::Word value;

    namespace types {
    using Word = uint;
    }
    """
    preprocessor = MetalPreprocessor()
    aliases = preprocessor._collect_local_type_alias_bindings(
        code,
        [(0, len(code))],
    )

    assert (
        preprocessor._canonicalize_type_aliases_at(
            "types::Word",
            aliases,
            code.index("types::Word"),
        )
        is None
    )


def test_preprocessor_reports_explicit_template_specialization_limit():
    code = """
    template <typename T>
    T cast_value(float value) {
        return T(value);
    }

    kernel void copy(device float* dst [[buffer(0)]]) {
        dst[0] = cast_value<float>(1.0);
        dst[1] = cast_value<half>(2.0);
    }
    """

    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        MetalPreprocessor(max_template_specializations=1).preprocess(code)

    assert "template specialization limit exceeded" in str(exc_info.value)
    assert (
        getattr(exc_info.value, "project_diagnostic_code", None)
        == "project.translate.metal-template-specialization"
    )
    assert getattr(exc_info.value, "missing_capabilities", None) == (
        "template.specialization",
    )


def test_preprocessor_dedupes_equivalent_explicit_template_helper_signatures():
    code = """
    template <typename T, typename IdxT, int Width>
    T load_value(device const T* src, IdxT index) {
        return src[index + Width];
    }

    kernel void copy(device const float* src [[buffer(0)]],
                     device float* dst [[buffer(1)]],
                     uint gid [[thread_position_in_grid]]) {
        dst[0] = load_value<float, uint, 4>(src, gid);
        dst[1] = load_value< float, uint, 4 >(src, gid);
        dst[2] = load_value<float /* same concrete type */, uint, 4>(src, gid);
    }
    """

    output = MetalPreprocessor(max_template_specializations=1).preprocess(code)

    assert output.count("float load_value_float_uint_4(") == 1
    assert output.count("load_value_float_uint_4(src, gid)") == 3
    assert "load_value<" not in output


def test_preprocessor_dedupes_scan_style_repeated_helper_calls_before_budget():
    calls = "\n".join(
        f"        acc = scan_step<float, int, 4, true>(acc, {index});"
        for index in range(24)
    )
    code = f"""
    template <typename T, typename OffsetT, int Width, bool Inclusive>
    T scan_step(T value, OffsetT offset) {{
        return value + T(offset) + T(Width);
    }}

    kernel void scan(device float* dst [[buffer(0)]]) {{
        float acc = 0.0;
{calls}
        dst[0] = acc;
    }}
    """

    output = MetalPreprocessor(max_template_specializations=1).preprocess(code)

    assert output.count("float scan_step_float_int_4_true(") == 1
    assert output.count("scan_step_float_int_4_true(acc,") == 24
    assert "scan_step<" not in output


def test_preprocessor_reports_template_specialization_limit_details():
    code = """
    template <typename T>
    T cast_value(float value) {
        return T(value);
    }

    kernel void copy(device float* dst [[buffer(0)]]) {
        dst[0] = cast_value<float>(1.0);
        dst[1] = cast_value<half>(2.0);
    }
    """

    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        MetalPreprocessor(
            max_template_specializations=1,
            template_specialization_limit_source=(
                "project.source_options.metal.max_template_specializations"
            ),
        ).preprocess(code)

    error = exc_info.value
    assert error.limit == 1
    assert error.limit_source == (
        "project.source_options.metal.max_template_specializations"
    )
    assert error.unique_specialization_count == 2
    assert error.requested_signature == "cast_value<half>"
    assert "2 unique concrete signatures requested" in str(error)
    assert "limit 1 from project.source_options.metal.max_template_specializations" in (
        str(error)
    )
    assert "Suggested action:" in str(error)


def test_preprocessor_expands_multiline_function_macro_invocation():
    code = """
    #define DECLARE_TYPED(name, type) type name;
    DECLARE_TYPED(
        value,
        float);
    """

    output = MetalPreprocessor().preprocess(code)

    assert "DECLARE_TYPED(" not in output
    assert "float value;" in output


def test_preprocessor_preserves_ordinary_multiline_function_call():
    code = """
    float make_value(float value) { return value; }
    float result = make_value(
        1.0f);
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float result = make_value(\n        1.0f);" in output


def test_preprocessor_preserves_directives_inside_ordinary_multiline_call():
    code = """
    #define USE_FIRST 1
    float choose(float left, float right) { return left + right; }
    float result = choose(
    #if USE_FIRST
        1.0f,
    #else
        2.0f,
    #endif
        3.0f);
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float result = choose(\n        1.0f,\n        3.0f);" in output
    assert "2.0f" not in output


def test_preprocessor_multiline_macro_matches_single_line_macro_semantics():
    definitions = r"""
    #define ADD(left, right) ((left) + (right))
    #define JOIN(left, right) left ## right
    #define NAME(value) #value
    #define DECLARE(name, expression, ...) \
        float JOIN(name, _value) = ADD(expression, __VA_ARGS__); \
        constant char* JOIN(name, _name) = NAME(name);
    """
    single_line = definitions + r"""
    DECLARE(sample, ADD(1.0f, 2.0f), 3.0f)
    """
    multiline = definitions + r"""
    DECLARE(
        sample,
        ADD(1.0f, 2.0f),
        3.0f)
    """

    single_output = MetalPreprocessor().preprocess(single_line)
    multiline_output = MetalPreprocessor().preprocess(multiline)

    def normalize_whitespace(text):
        return re.sub(r"\s+", " ", text).strip()

    assert normalize_whitespace(multiline_output) == normalize_whitespace(single_output)
    assert "float sample_value" in multiline_output
    assert 'constant char* sample_name = "sample";' in multiline_output


def test_preprocessor_multiline_macro_ignores_argument_comment_and_literal_parens():
    code = r"""
    #define PASS(value) value
    #define ADD(left, right) ((left) + (right))
    constant char* text = PASS(
        "literal ),( text");
    float value = ADD(
        PASS(1.0f /* unmatched ) and , */), // unmatched (
        2.0f);
    """

    output = MetalPreprocessor().preprocess(code)

    assert 'constant char* text = "literal ),( text";' in output
    assert "float value = ((1.0f) + (2.0f));" in output
    assert "PASS(" not in output
    assert "ADD(" not in output


def test_preprocessor_reports_unterminated_multiline_function_macro_call():
    code = """
    #define DECLARE_TYPED(name, type) type name;
    DECLARE_TYPED(
        value,
        float
    """

    with pytest.raises(MetalMacroExpansionError) as exc_info:
        MetalPreprocessor().preprocess(code, file_path="unterminated.metal")

    error = exc_info.value
    assert error.project_diagnostic_code == (
        "project.translate.metal-macro-expansion-invalid"
    )
    assert error.missing_capabilities == ("metal.function-macro-expansion",)
    assert error.macro_name == "DECLARE_TYPED"
    assert error.reason == "unterminated-function-macro-invocation"
    assert error.source_location["file"] == "unterminated.metal"
    assert error.source_location["line"] == 3
    assert error.source_location["column"] == 5
    assert error.source_location["length"] == len("DECLARE_TYPED")


def test_preprocessor_include_with_search_path(tmp_path):
    include_file = tmp_path / "constants.metal"
    include_file.write_text("constant int from_include = 7;\n", encoding="utf-8")
    code = """
    #include "constants.metal"
    int value = from_include;
    """

    values = token_values(
        code,
        include_paths=[str(tmp_path)],
        file_path=str(tmp_path / "main.metal"),
    )

    assert "from_include" in values
    assert '"constants.metal"' not in values


def test_preprocessor_include_honors_pragma_once(tmp_path):
    include_file = tmp_path / "constants.metal"
    include_file.write_text(
        "#pragma once\nconstant int guarded = 7;\n", encoding="utf-8"
    )
    code = """
    #include "constants.metal"
    #include "constants.metal"
    int value = guarded;
    """

    output = MetalPreprocessor(include_paths=[str(tmp_path)]).preprocess(
        code,
        file_path=str(tmp_path / "main.metal"),
    )

    assert output.count("guarded") == 2
    assert "#pragma once" not in output


def test_unresolved_system_include_is_preserved():
    code = """
    #include <metal_stdlib>
    using namespace metal;
    """

    output = MetalPreprocessor().preprocess(code)
    values = token_values(code)

    assert "#include <metal_stdlib>" in output
    assert "#include <metal_stdlib>" in values
    assert "using" in values


def test_dawn_tint_warning_prologue_is_stripped_before_msl():
    # Reduced from:
    # Repo: https://dawn.googlesource.com/dawn
    # Commit: 78a171ad2ed7f7265cfc3dd52e4e7a637a099df0
    # Path: test/tint/bug/tint/2201.wgsl.expected.msl
    code = """
    <dawn>/test/tint/bug/tint/2201.wgsl:9:9 warning: code is unreachable
            let _e16_ = vec2(false, false);
            ^^^^^^^^^

    #include <metal_stdlib>
    using namespace metal;
    kernel void v() {}
    """

    output = MetalPreprocessor().preprocess(code)

    assert output.lstrip().startswith("#include <metal_stdlib>")
    assert "warning: code is unreachable" not in output


def test_diagnostic_error_prologue_is_preserved():
    code = """
    <dawn>/test/tint/broken.wgsl:1:1 error: invalid shader

    #include <metal_stdlib>
    using namespace metal;
    kernel void v() {}
    """

    output = MetalPreprocessor().preprocess(code)

    assert "error: invalid shader" in output


def test_target_conditionals_simulator_macro_defaults_to_device_import():
    code = """
    #include <TargetConditionals.h>
    #ifndef TARGET_OS_SIMULATOR
    #error TARGET_OS_SIMULATOR not defined. Check <TargetConditionals.h>
    #endif
    #if TARGET_OS_SIMULATOR
    int simulator_only = ;
    #else
    int device_import = 1;
    #endif
    """

    values = token_values(code)

    assert "device_import" in values
    assert "simulator_only" not in values


def test_has_include_checks_include_paths_from_metalpetal_header(tmp_path):
    # Reduced from:
    # Repo: https://github.com/MetalPetal/MetalPetal
    # Commit: f9b78897bd4214bb097f352a1bde0a4f4a1e2ddb
    # Path: Frameworks/MetalPetal/MTIContext+Internal.h
    package_header = tmp_path / "MetalPetal" / "MetalPetal.h"
    package_header.parent.mkdir()
    package_header.write_text("// package umbrella\n", encoding="utf-8")
    code = """
    #if __has_include(<MetalPetal/MetalPetal.h>)
    int package_layout = 1;
    #else
    int local_layout = 1;
    #endif
    """

    values = token_values(code, include_paths=[str(tmp_path)])

    assert "package_layout" in values
    assert "local_layout" not in values


def test_strict_missing_include_raises(tmp_path):
    code = '#include "missing.metal"\nint value = 1;'

    with pytest.raises(FileNotFoundError, match="Include not found: missing.metal"):
        MetalLexer(
            code,
            include_paths=[str(tmp_path)],
            strict_preprocessor=True,
            file_path=str(tmp_path / "main.metal"),
        ).tokenize()


def test_parser_uses_preprocessed_conditionals():
    code = """
    #define ENABLE_BODY 1
    #if ENABLE_BODY
    void main() {
        int value = 1;
    }
    #else
    void broken() {
        int value = ;
    }
    #endif
    """

    tokens = MetalLexer(code).tokenize()
    ast = MetalParser(tokens).parse()

    assert ast is not None
    assert [func.name for func in ast.functions] == ["main"]


def test_preprocessor_can_be_disabled_for_raw_directive_tokens():
    code = """
    #define VALUE 1
    int value = VALUE;
    """

    values = token_values(code, preprocess=False)

    assert "#define VALUE 1" in values
    assert "VALUE" in values


def test_find_and_materialize_template_struct():
    # Foundation for the struct-template materializer (issue #1354): detect a
    # struct template and materialize a concrete instantiation by substituting
    # both type and non-type parameters and renaming the declaration.
    code = """
    template <typename T, int N>
    struct Tile {
        T data[N];
        T sum() {
            T total = T(0);
            for (int i = 0; i < N; ++i) {
                total += data[i];
            }
            return total;
        }
    };
    """
    preprocessor = MetalPreprocessor()
    structs = preprocessor._find_template_structs(code)
    assert len(structs) == 1
    struct = structs[0]
    assert struct.name == "Tile"
    assert struct.template_parameters == ["T", "N"]

    materialized = preprocessor._materialize_template_struct_with_name(
        struct, ["float", "4"], "Tile_float_4"
    )
    assert "struct Tile_float_4" in materialized
    assert "float data[4];" in materialized
    assert "for (int i = 0; i < 4; ++i)" in materialized
    assert "float total = float(0);" in materialized
    # Template parameters and the template<> header must not leak through.
    assert "[N]" not in materialized
    assert "template" not in materialized


def test_materialize_template_struct_requires_all_parameters():
    code = """
    template <typename T>
    struct Box {
        T value;
    };
    """
    preprocessor = MetalPreprocessor()
    struct = preprocessor._find_template_structs(code)[0]
    # No arguments for a required parameter -> not materialized.
    assert (
        preprocessor._materialize_template_struct_with_name(struct, [], "Box_x") == ""
    )


def test_preprocessor_materializes_struct_template_instantiation():
    # Wiring the struct-template materializer (issue #1354): a concrete
    # `StructName<args>` type reference is rewritten to a materialized concrete
    # struct, the counterpart of the function-template call materializer.
    code = """
    template <typename T, int N>
    struct Tile {
        T data[N];
    };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Tile<float, 4> tile;
        tile.data[0] = out[i];
        out[i] = tile.data[0];
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "Tile_float_4 tile;" in output
    assert "struct Tile_float_4 {" in output
    assert "float data[4];" in output
    # The materialized concrete struct is terminated with a semicolon.
    assert output.rstrip().endswith(";")
    # No residual instantiation survives.
    assert "Tile<float, 4>" not in output


def test_preprocessor_preserves_dependent_non_type_default_precedence():
    code = """
    template <
        short BROWS,
        short BCOLS,
        short tgp_size,
        short n_reads = (BCOLS * BROWS) / (tgp_size),
        short TCOLS = BCOLS / n_reads,
        short TROWS = tgp_size / TCOLS>
    struct Loader {
        static void clear(threadgroup float* dst) {
            for (short i = 0; i < BROWS; i += TROWS) {
                dst[i] = float(TCOLS + n_reads);
            }
        }
    };
    """
    preprocessor = MetalPreprocessor()
    struct = preprocessor._find_template_structs(code)[0]

    bindings, variadic = preprocessor._template_argument_bindings(
        struct,
        ["32", "32", "128"],
    )
    materialized = preprocessor._materialize_template_struct_with_name(
        struct,
        ["32", "32", "128"],
        "Loader_32_32_128",
    )

    assert variadic == {}
    assert preprocessor._evaluate_static_integral_expression(bindings["n_reads"]) == (
        True,
        8,
    )
    assert preprocessor._evaluate_static_integral_expression(bindings["TCOLS"]) == (
        True,
        4,
    )
    assert preprocessor._evaluate_static_integral_expression(bindings["TROWS"]) == (
        True,
        32,
    )
    assert "i += 32" in materialized
    assert "i += (((128 / 32) / (32 * 32)) / 128)" not in materialized


def test_preprocessor_materializes_nested_struct_template_instantiations():
    # Nested instantiations resolve through iteration: materializing Outer
    # surfaces a concrete Inner<float, 8> reference, which is then materialized.
    code = """
    template <typename T, int N> struct Inner { T vals[N]; };
    template <typename T, int N> struct Outer { Inner<T, N> inner; };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Outer<float, 8> o;
        out[i] = o.inner.vals[0];
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "Outer_float_8 o;" in output
    assert "struct Outer_float_8 {" in output
    assert "Inner_float_8 inner;" in output
    assert "struct Inner_float_8 {" in output
    assert "float vals[8];" in output
    assert "Outer<float, 8>" not in output
    assert "Inner<float, 8>" not in output


def test_preprocessor_materializes_nested_struct_with_enclosing_static_constant():
    code = """
    template <int Threads>
    struct Loader {
        static constexpr int reads = 256 / Threads;

        struct alignas(reads * sizeof(float)) ReadVector {
            uint8_t data[reads * sizeof(float)];
        };
    };

    template <int Rows, int Columns>
    struct Kernel {
        static constexpr int thread_count = Rows * Columns;
        using loader_t = Loader<thread_count>;
        loader_t loader;
    };

    Kernel<4, 8> kernel;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Kernel_4_8" in output
    assert "using loader_t = Loader_32;" in output
    assert "struct Loader_32" in output
    assert "alignas(8 * sizeof(float))" in output
    assert "uint8_t data[8 * sizeof(float)];" in output
    assert "Loader_thread_count" not in output


def test_preprocessor_resolves_owner_alias_before_nested_struct_materialization():
    code = """
    template <typename T, int Rows, int Columns>
    struct BaseFrag {
        using value_type = T;
        static constexpr int width = Columns;
        T values[Rows * Columns];
    };

    template <typename T, int Rows, int Columns, typename Frag>
    struct Tile {
        static constexpr int width = Frag::width;
        typename Frag::value_type values[Rows * Columns];
    };

    template <typename T, int Rows, int Columns>
    struct Kernel {
        static constexpr int frag_size = 8;
        using frag_t = BaseFrag<T, frag_size, frag_size>;
        Tile<T, Rows, Columns, frag_t> tile;
    };

    Kernel<float, 4, 1> kernel;
    """
    preprocessor = MetalPreprocessor()

    output = preprocessor.preprocess(code)

    tile_name = "Tile_float_4_1_BaseFrag_float_8_8"
    tile_body = output.split(f"struct {tile_name} {{", 1)[1].split("};", 1)[0]
    assert f"{tile_name} tile;" in output
    assert "BaseFrag_float_8_8::width" in tile_body
    # The substituted `typename Frag::value_type` names the concrete owner's alias target.
    assert "float values[4 * 1];" in tile_body
    assert "value_type" not in tile_body
    assert "frag_t" not in tile_name
    assert "frag_t" not in tile_body
    assert preprocessor._materialized_struct_specializations[tile_name] == (
        "Tile",
        ("float", "4", "1", "BaseFrag_float_8_8"),
    )
    assert "frag_t" not in repr(
        preprocessor._materialized_struct_specializations[tile_name]
    )


def test_preprocessor_resolves_shadowed_owner_aliases_independently():
    code = """
    template <typename T, int Width>
    struct BaseFrag {
        using value_type = T;
        T values[Width];
    };

    template <typename Frag>
    struct Tile {
        typename Frag::value_type value;
    };

    template <typename T>
    struct NarrowKernel {
        using frag_t = BaseFrag<T, 4>;
        Tile<frag_t> tile;
    };

    template <typename T>
    struct WideKernel {
        using frag_t = BaseFrag<T, 8>;
        Tile<frag_t> tile;
    };

    NarrowKernel<float> narrow;
    WideKernel<half> wide;
    """
    preprocessor = MetalPreprocessor()

    output = preprocessor.preprocess(code)

    expected = {
        "Tile_BaseFrag_float_4": ("Tile", ("BaseFrag_float_4",)),
        "Tile_BaseFrag_half_8": ("Tile", ("BaseFrag_half_8",)),
    }
    tile_specializations = {
        name: provenance
        for name, provenance in (
            preprocessor._materialized_struct_specializations.items()
        )
        if provenance[0] == "Tile"
    }
    assert tile_specializations == expected
    for tile_name in expected:
        tile_body = output.split(f"struct {tile_name} {{", 1)[1].split("};", 1)[0]
        assert f"{tile_name} tile;" in output
        assert "frag_t" not in tile_name
        assert "frag_t" not in tile_body
    assert "frag_t" not in repr(tile_specializations)


def test_preprocessor_dedupes_nested_struct_aliases_by_canonical_target():
    code = """
    template <typename T, int Width>
    struct BaseFrag {
        T values[Width];
    };

    template <typename Frag>
    struct Tile {
        Frag frag;
    };

    template <typename T>
    struct Kernel {
        static constexpr int frag_size = 8;
        using base_frag_t = BaseFrag<T, frag_size>;
        using first_frag_t = base_frag_t;
        using second_frag_t = BaseFrag<T, frag_size>;
        Tile<first_frag_t> first;
        Tile<second_frag_t> second;
    };

    Kernel<float> kernel;
    """
    preprocessor = MetalPreprocessor()

    output = preprocessor.preprocess(code)

    tile_name = "Tile_BaseFrag_float_8"
    tile_body = output.split(f"struct {tile_name} {{", 1)[1].split("};", 1)[0]
    tile_specializations = {
        name: provenance
        for name, provenance in (
            preprocessor._materialized_struct_specializations.items()
        )
        if provenance[0] == "Tile"
    }
    assert output.count(f"struct {tile_name} {{") == 1
    assert f"{tile_name} first;" in output
    assert f"{tile_name} second;" in output
    assert tile_specializations == {
        tile_name: ("Tile", ("BaseFrag_float_8",)),
    }
    for alias in ("base_frag_t", "first_frag_t", "second_frag_t"):
        assert alias not in tile_name
        assert alias not in tile_body
        assert alias not in repr(tile_specializations)


def test_preprocessor_reuses_materialized_struct_across_calls():
    code = """
    template <typename T>
    struct Value {
        T data;
    };

    Value<float> first;
    """
    preprocessor = MetalPreprocessor()

    first_output = preprocessor._materialize_explicit_template_struct_instantiations(
        code
    )
    second_output = preprocessor._materialize_explicit_template_struct_instantiations(
        first_output + "\nValue<float> second;\n"
    )

    assert first_output.count("struct Value_float {") == 1
    assert second_output.count("struct Value_float {") == 1
    assert "Value_float first;" in second_output
    assert "Value_float second;" in second_output
    assert preprocessor._materialized_struct_specializations["Value_float"] == (
        "Value",
        ("float",),
    )


def test_preprocessor_reuses_partial_struct_with_scoped_alias_across_calls():
    code = """
    template <typename T, int Rows, int Columns>
    struct BaseFrag {
        static constexpr int elements = Rows * Columns;
    };

    template <typename T>
    struct BaseFrag<T, 8, 8> {
        static constexpr int elements = 4;
        using frag_type = metal::vec<T, elements>;
    };

    int first_elements = BaseFrag<float, 8, 8>::elements;
    using first_frag_type = typename BaseFrag<float, 8, 8>::frag_type;
    """
    preprocessor = MetalPreprocessor()

    first_output = preprocessor._materialize_explicit_template_struct_instantiations(
        code
    )
    second_output = preprocessor._materialize_explicit_template_struct_instantiations(
        first_output + """
        int second_elements = BaseFrag<float, 8, 8>::elements;
        using second_frag_type = typename BaseFrag<float, 8, 8>::frag_type;
        """
    )

    assert first_output.count("struct BaseFrag_float_8_8 {") == 1
    assert "using frag_type = metal::vec<float, 4>;" in first_output
    assert second_output.count("struct BaseFrag_float_8_8 {") == 1
    assert "int first_elements = BaseFrag_float_8_8::elements;" in second_output
    assert "int second_elements = BaseFrag_float_8_8::elements;" in second_output
    assert (
        "using first_frag_type = typename BaseFrag_float_8_8::frag_type;"
        in second_output
    )
    assert (
        "using second_frag_type = typename BaseFrag_float_8_8::frag_type;"
        in second_output
    )
    assert preprocessor._materialized_struct_specializations["BaseFrag_float_8_8"] == (
        "BaseFrag",
        ("float", "8", "8"),
    )


def test_preprocessor_rematerializes_struct_when_cached_declaration_is_absent():
    code = """
    template <typename T>
    struct Value {
        T data;
    };

    Value<float> value;
    """
    preprocessor = MetalPreprocessor()

    first_output = preprocessor._materialize_explicit_template_struct_instantiations(
        code
    )
    assert "struct Value_float {" not in code
    assert preprocessor._materialized_struct_specializations["Value_float"] == (
        "Value",
        ("float",),
    )

    rematerialized_output = (
        preprocessor._materialize_explicit_template_struct_instantiations(code)
    )

    assert first_output.count("struct Value_float {") == 1
    assert rematerialized_output.count("struct Value_float {") == 1
    assert "Value_float value;" in rematerialized_output
    assert preprocessor._materialized_struct_specializations["Value_float"] == (
        "Value",
        ("float",),
    )


def test_preprocessor_bounds_owner_alias_materialization_work():
    class CountingWorkBudget:
        def __init__(self):
            self.used = 0
            self.contexts = []

        def consume(self, amount, **kwargs):
            self.used += amount
            self.contexts.append(kwargs.get("context"))

    uses = "\n".join(
        f"Kernel<float, {width}> kernel_{width};" for width in range(1, 33)
    )
    code = f"""
    template <typename T, int Width>
    struct BaseFrag {{ T values[Width]; }};

    template <typename Frag>
    struct Tile {{ Frag frag; }};

    template <typename T, int Width>
    struct Kernel {{
        using frag_t = BaseFrag<T, Width>;
        Tile<frag_t> tile;
    }};

    {uses}
    """
    preprocessor = MetalPreprocessor(max_template_specializations=256)
    work_budget = CountingWorkBudget()

    output = preprocessor._materialize_explicit_template_struct_instantiations(
        code,
        work_budget=work_budget,
    )

    assert output.count("struct Tile_BaseFrag_float_") == 32
    assert "struct Tile_frag_t" not in output
    assert work_budget.used == 96
    assert all(
        context.startswith("reachable concrete struct '")
        for context in work_budget.contexts
    )


def test_preprocessor_folds_recursive_struct_non_type_arguments_for_partial_selection():
    class CountingWorkBudget:
        def __init__(self):
            self.used = 0

        def consume(self, amount, **_kwargs):
            self.used += amount

    code = """
    template <int Dim, typename OffsetT = int, bool General = true>
    struct Looped {
        Looped<Dim - 1, OffsetT, General> inner;
    };

    template <typename OffsetT>
    struct Looped<1, OffsetT, false> {
        OffsetT offset;
    };

    Looped<2, int, (2 > 2)> loop;
    """
    preprocessor = MetalPreprocessor(max_template_specializations=16)
    work_budget = CountingWorkBudget()

    output = preprocessor._materialize_explicit_template_struct_instantiations(
        code,
        work_budget=work_budget,
        allow_partial_object_specializations=True,
    )

    # `(2 > 2)` and `false` name one specialization, and the recursively
    # substituted Dim/General values are folded, so the terminal partial
    # specialization is selected after one bounded step.
    assert "Looped_2_int_false loop;" in output
    assert "Looped_1_int_false inner;" in output
    assert output.count("struct Looped_2_int_false {") == 1
    assert output.count("struct Looped_1_int_false {") == 1
    assert "Looped_2_1" not in output
    assert work_budget.used == 2
    assert preprocessor._materialized_struct_specializations == {
        "Looped_1_int_false": ("Looped", ("1", "int", "false")),
        "Looped_2_int_false": ("Looped", ("2", "int", "false")),
    }


def test_preprocessor_reports_dependent_owner_alias_at_nested_instantiation():
    code = """
    template <typename Frag>
    struct Tile {
        Frag value;
    };

    struct Kernel {
        using first_frag_t = second_frag_t;
        using second_frag_t = first_frag_t;
        Tile<first_frag_t> tile;
    };
    """

    with pytest.raises(MetalTemplateSpecializationError) as caught:
        MetalPreprocessor().preprocess(code)

    error = caught.value
    assert "owner-scoped alias 'second_frag_t' dependent" in str(error)
    assert error.requested_signature == "Tile<second_frag_t>"
    assert error.source_location == {
        "line": 10,
        "column": 9,
        "offset": 192,
        "length": 18,
        "endLine": 10,
        "endColumn": 27,
        "endOffset": 210,
    }


def test_preprocessor_materializes_nested_tile_dimensions_from_static_constants():
    code = """
    template <int Rows, int Columns>
    struct Tile {
        float values[Rows * Columns];
    };

    template <int BlockRows, int BlockColumns>
    struct Matrix {
        static constexpr int tile_rows = BlockRows / 8;
        static constexpr int tile_columns = BlockColumns / 8;
        using tile_t = Tile<tile_rows, tile_columns>;
        tile_t tile;
    };

    Matrix<64, 32> matrix;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Matrix_64_32" in output
    assert "using tile_t = Tile_8_4;" in output
    assert "struct Tile_8_4" in output
    assert "float values[8 * 4];" in output
    assert "Tile_tile_rows_tile_columns" not in output


def test_preprocessor_concretizes_nested_ternary_stride_arguments():
    code = """
    template <typename T, int Lda, int Ldb>
    struct Block {
        T value;
    };

    template <typename T, int BM, int BN, int BK, bool TransposeA, bool TransposeB>
    struct Kernel {
        static constexpr int padding = 16 / sizeof(T);
        using block_t = Block<
            T,
            TransposeA ? BM + padding : BK + padding,
            TransposeB ? BK + padding : BN + padding>;
        block_t block;
    };

    Kernel<half, 64, 64, 16, false, false> kernel;
    """

    output = MetalPreprocessor().preprocess(code)
    concrete = output.split("struct Kernel_half_64_64_16_false_false", 1)[1].split(
        "};", 1
    )[0]

    expected_alias = "using block_t = Block_half_24_72;"
    assert expected_alias in concrete
    assert "sizeof_half" not in concrete
    assert "BM" not in concrete
    assert "BN" not in concrete
    assert "BK" not in concrete


def test_materialized_static_layout_substitution_preserves_method_shadowing():
    code = """
    template <int Threads>
    struct Layout {
        static constexpr int width = Threads * 2;

        struct alignas(width) Storage {
            uint8_t data[width];
        };

        int read(int width) const {
            return width;
        }
    };

    Layout<4> layout;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct alignas(8) Storage" in output
    assert "uint8_t data[8];" in output
    assert (
        "int Layout_4__read(thread const Layout_4& self [[maybe_unused]], int width)"
        in output
    )
    assert "return width;" in output


def test_materialized_static_layout_substitutes_equality_operands():
    code = """
    template <int Width>
    struct Layout {
        static constexpr int width = Width;
        bool matches[width == 4 ? 1 : 2];
    };

    Layout<4> layout;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "bool matches[4 == 4 ? 1 : 2];" in output


def test_materialized_static_layout_substitution_leaves_cycles_unresolved():
    code = """
    template <int Threads>
    struct Layout {
        static constexpr int first = second;
        static constexpr int second = first;
        uint8_t data[first];
    };

    Layout<4> layout;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "static constexpr int first = second;" in output
    assert "static constexpr int second = first;" in output
    assert "uint8_t data[first];" in output


def test_materialized_static_constant_folds_concrete_sizeof_for_layout():
    code = """
    template <typename T>
    struct Layout {
        static constexpr int padding = 16 / sizeof(T);
        uint8_t data[padding];
    };

    Layout<float> layout;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "static constexpr int padding = 16 / sizeof(float);" in output
    assert "uint8_t data[4];" in output


def test_preprocessor_resolves_local_sizeof_constants_through_type_aliases():
    code = """
    template <int Padding>
    struct Block {
        uint8_t data[Padding];
    };

    void float_layout() {
        using Scalar = float;
        constexpr int padding = 16 / sizeof(Scalar);
        Block<padding> value;
    }

    void half_layout() {
        using Scalar = half;
        constexpr int padding = 16 / sizeof(Scalar);
        Block<padding> value;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Block_4 value;" in output
    assert "Block_8 value;" in output
    assert "uint8_t data[4];" in output
    assert "uint8_t data[8];" in output
    assert "Block_padding" not in output


def test_template_argument_static_constant_substitution_skips_qualified_members():
    output = MetalPreprocessor()._substitute_template_argument_static_constants(
        "Other::thread_count + Other :: thread_count + "
        "(true ? thread_count : thread_count)",
        {"thread_count": "32"},
    )

    assert output == ("Other::thread_count + Other :: thread_count + (true ? 32 : 32)")


def test_preprocessor_selects_full_struct_specialization_by_argument_key():
    code = """
    template <int Rows> struct Tile { float values[Rows]; };

    template <typename T, int Rows>
    struct Trait {
        static constexpr int tile_rows = Rows / 2;
        Tile<tile_rows> tile;
        T value;
    };

    template <> struct Trait<bool, 8> { int value; };

    [[kernel]] void k(
        device int* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Trait<bool, 8> specialized;
        Trait<float, 8> primary;
        out[i] = specialized.value + int(primary.value);
    }
    """
    output = MetalPreprocessor().preprocess(code)

    # The specialization has its own member, not those of the primary template.
    assert "Trait_bool_8 specialized;" in output
    assert re.search(r"struct Trait_bool_8 \{\s*int value;\s*\}", output)
    assert "Trait_float_8 primary;" in output
    assert "struct Trait_float_8" in output
    assert "Tile_4 tile;" in output
    assert "struct Tile_4" in output


def test_preprocessor_matches_full_struct_specialization_across_default_arguments():
    code = """
    template <typename T, typename U = float>
    struct Trait {
        T value;
    };

    template <>
    struct Trait<bool> {
        int value;
    };

    Trait<bool, float> specialized;
    Trait<int> primary;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Trait_bool_float specialized;" in output
    assert re.search(r"struct Trait_bool_float \{\s*int value;\s*\}", output)
    assert "Trait_int primary;" in output
    assert "struct Trait_int" in output


@pytest.mark.parametrize(
    "alias_declaration",
    [
        pytest.param("typedef float U;", id="typedef"),
        pytest.param("using U = float;", id="using"),
        pytest.param(
            "typedef float Base;\n        typedef Base U;",
            id="typedef-chain",
        ),
        pytest.param(
            "using Base = float;\n        using U = Base;",
            id="using-chain",
        ),
    ],
)
def test_preprocessor_resolves_local_alias_before_struct_specialization_selection(
    alias_declaration,
):
    code = f"""
    template <typename T>
    struct Limits {{
        static constexpr constant T finite_min = T(-1);
    }};

    template <>
    struct Limits<float> {{
        static constexpr constant float finite_min =
            -metal::numeric_limits<float>::max();
    }};

    template <typename T>
    [[kernel]] void use_limit(device T* out [[buffer(0)]]) {{
        {alias_declaration}
        out[0] = T(Limits<U>::finite_min);
    }}

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("use_limit_float", use_limit, float)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Limits_float" not in output
    assert "Limits<float>::finite_min" in output
    assert output.count("struct Limits<float>") == 1
    assert "metal::numeric_limits<float>::max()" in output


def test_preprocessor_materializes_struct_through_nearest_local_alias():
    code = """
    template <typename T>
    struct Box {
        T value;
    };

    [[kernel]] void use_box(device float* out [[buffer(0)]]) {
        using U = float;
        Box<U> outer;
        {
            using U = half;
            Box<U> inner;
            out[0] = float(inner.value);
        }
        Box<U> restored;
        out[1] = outer.value + restored.value;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Box_float outer;" in output
    assert "Box_half inner;" in output
    assert "Box_float restored;" in output
    assert output.count("struct Box_float") == 1
    assert output.count("struct Box_half") == 1
    assert "Box_U" not in output


def test_preprocessor_resolves_function_local_integral_constants_lexically():
    code = """
    template <typename T, int BM, int Loads>
    struct BlockLoader {
        T values[BM * Loads];
    };

    void first() {
        constexpr int WM = 4;
        BlockLoader<float, 32, (32 / (8 * WM)) * 1> outer;
        {
            BlockLoader<float, 32, (32 / (8 * WM)) * 1> before_shadow;
            constexpr int WM = 2;
            BlockLoader<float, 32, (32 / (8 * WM)) * 1> inner;
        }
        BlockLoader<float, 32, (32 / (8 * WM)) * 1> restored;
    }

    void second() {
        constexpr int WM = 1;
        BlockLoader<float, 32, (32 / (8 * WM)) * 1> conflicting;
    }

    void third() {
        constexpr int Width = 4;
        BlockLoader<float, 32, (32 / (8 * Width)) * 1> equivalent;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    outer = "BlockLoader_float_32_1"
    inner = "BlockLoader_float_32_2"
    conflicting = "BlockLoader_float_32_4"
    assert f"{outer} outer;" in output
    assert f"{outer} before_shadow;" in output
    assert f"{inner} inner;" in output
    assert f"{outer} restored;" in output
    assert f"{conflicting} conflicting;" in output
    assert f"{outer} equivalent;" in output
    assert output.count(f"struct {outer} {{") == 1
    assert output.count(f"struct {inner} {{") == 1
    assert output.count(f"struct {conflicting} {{") == 1
    assert "BlockLoader_float_32_32_8_WM_1" not in output


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("true ? 4 : 2", 4),
        ("(false) ? (4) : (2)", 2),
        ("false ? 1 : true ? 5 : 6", 5),
        ("true ? (false ? 1 : 2) : 3", 2),
        ("(false ? 1 : 2) ? 3 : 4", 3),
        ("(true ? 4 : 3) * 2", 8),
        ("(1 & 2) == 0 ? 4 : 5", 4),
        ("1 & (2 == 0) ? 4 : 5", 5),
        ("(!0) < 0 ? 4 : 5", 5),
        ("true ? ((3 < 2) < 1) : 9", 1),
    ],
)
def test_preprocessor_folds_cpp_integral_conditional_expressions(expression, expected):
    assert MetalPreprocessor()._evaluate_static_integral_expression(expression) == (
        True,
        expected,
    )


@pytest.mark.parametrize(
    "expression",
    [
        "true ? 4",
        "true ? : 2",
        "true ? 4 :",
        "true ? 4 : 2 : 1",
        "(true ? 4 : 2",
        "4 if true else 2",
        'true ? 4 : "x"',
        "true ? -1 : 0xffffffff",
        "ns::flag ? 1 : 2",
        "1 & 2 == 0 ? 4 : 5",
        "!0 < 0 ? 4 : 5",
        "true ? 3 < 2 < 1 : 9",
    ],
)
def test_preprocessor_rejects_malformed_integral_conditional_expressions(expression):
    assert MetalPreprocessor()._evaluate_static_integral_expression(expression) == (
        False,
        None,
    )


def test_preprocessor_materializes_nested_struct_from_local_conditional_constants():
    code = """
    template <typename T, int Rows, int Columns>
    struct Tile {
        T values[Rows * Columns];
    };

    template <typename T, int M, int N, bool Transpose>
    [[kernel]] void compute(device T* out [[buffer(0)]]) {
        constexpr short base_rows = M;
        constexpr short base_columns = N;
        constexpr short rows = Transpose ? base_columns : base_rows;
        constexpr short columns = Transpose ? base_rows : base_columns;
        constexpr short half_rows = rows / 2;
        Tile<T, half_rows, columns> tile;
        out[0] = T(sizeof(tile.values));
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("compute_float", compute, float, 2, 4, true)
    instantiate_kernel("compute_float_row_major", compute, float, 2, 4, false)
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Tile_float_2_2" in output
    assert "Tile_float_2_2 tile;" in output
    assert "struct Tile_float_1_4" in output
    assert "Tile_float_1_4 tile;" in output
    assert "Tile_float_half_rows_columns" not in output
    assert "Tile<T, half_rows, columns>" not in output


def test_preprocessor_propagates_constexpr_helper_results_to_local_array_and_call():
    code = """
    constexpr int word_bits = 32;
    constexpr int quad_width = 4;

    template <short PackBits, short Bits>
    constexpr short get_pack_factor() {
        return PackBits / Bits;
    }

    template <typename T, int Count>
    void load_vector(const device T* source, thread T* values) {
        for (int index = 0; index < Count; ++index) {
            values[index] = source[index];
        }
    }

    template <typename T, int Bits>
    [[kernel]] void dispatch(
        const device T* source [[buffer(0)]],
        device T* output [[buffer(1)]]) {
        constexpr int packs_per_thread = quad_width / 2;
        constexpr int pack_factor = get_pack_factor<word_bits, Bits>();
        constexpr int values_per_thread = pack_factor * packs_per_thread;
        thread T values[values_per_thread];
        load_vector<T, values_per_thread>(source, values);
        output[0] = values[0];
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("dispatch_float_4", dispatch, float, 4)
    """

    output = MetalPreprocessor().preprocess(code)

    assert re.search(r"thread\s+float\s+values\s*\[\s*16\s*\]\s*;", output)
    assert "load_vector_float_16(source, values)" in output
    assert "void load_vector_float_16(" in output
    assert re.search(r"index\s*<\s*16", output)
    assert "load_vector_float_values_per_thread" not in output
    assert not re.search(r"values\s*\[\s*values_per_thread\s*\]", output)


def test_preprocessor_does_not_treat_file_scope_type_alias_as_local_constant():
    code = """
    typedef int bfloat16_t;

    template <typename T>
    void consume_type() {}

    void dispatch() {
        consume_type<bfloat16_t>();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void consume_type_bfloat16_t()" in output
    assert "consume_type_bfloat16_t();" in output


def test_preprocessor_resolves_namespace_constexpr_during_materialization():
    code = """
    namespace kernels {
    constexpr int word_bits = 32;

    template <typename T, int Count>
    void consume(thread T* values) {
        values[0] = T(Count);
    }

    template <typename T, int Bits>
    [[kernel]] void dispatch(device T* output [[buffer(0)]]) {
        constexpr int values_per_thread = word_bits / Bits;
        thread T values[values_per_thread];
        consume<T, values_per_thread>(values);
        output[0] = values[0];
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("dispatch_float_4", dispatch, float, 4)
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert re.search(r"thread\s+float\s+values\s*\[\s*8\s*\]\s*;", output)
    assert "consume_float_8(values)" in output
    assert "consume_float_values_per_thread" not in output


@pytest.mark.parametrize(
    "declaration",
    [
        pytest.param(
            "namespace other { constexpr int word_bits = 32; }",
            id="sibling-namespace",
        ),
        pytest.param(
            "",
            id="undeclared",
        ),
    ],
)
def test_preprocessor_does_not_import_constexpr_from_unrelated_namespace(
    declaration,
):
    code = f"""
    {declaration}

    namespace kernels {{
    template <int Count>
    void consume(device int* output) {{}}

    template <int Bits>
    [[kernel]] void dispatch(device int* output [[buffer(0)]]) {{
        constexpr int values_per_thread = word_bits / Bits;
        consume<values_per_thread>(output);
    }}

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("dispatch_4", dispatch, 4)
    }}
    """

    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        MetalPreprocessor().preprocess(code)

    assert exc_info.value.unresolved_local_constants == ("values_per_thread",)


def test_preprocessor_parameter_shadows_namespace_constexpr_during_materialization():
    code = """
    namespace kernels {
    constexpr int word_bits = 32;

    template <int Count>
    void consume(device int* output) {}

    template <int Bits>
    [[kernel]] void dispatch(
        device int* output [[buffer(0)]],
        int word_bits) {
        constexpr int values_per_thread = word_bits / Bits;
        consume<values_per_thread>(output);
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("dispatch_4", dispatch, 4)
    }
    """

    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        MetalPreprocessor().preprocess(code)

    assert exc_info.value.unresolved_local_constants == ("values_per_thread",)


@pytest.mark.parametrize(
    "function_body",
    [
        pytest.param(
            """
            constexpr int values_per_thread = get_pack_factor<32, 4>() * 2;
            {
                int values_per_thread = runtime_count;
                consume_count<values_per_thread>(output);
            }
            """,
            id="shadowed-by-mutable-local",
        ),
        pytest.param(
            """
            constexpr int values_per_thread = values_per_thread * 2;
            consume_count<values_per_thread>(output);
            """,
            id="self-reference",
        ),
        pytest.param(
            """
            constexpr int values_per_thread = pack_factor * 2;
            constexpr int pack_factor = get_pack_factor<32, 4>();
            consume_count<values_per_thread>(output);
            """,
            id="forward-reference",
        ),
        pytest.param(
            """
            constexpr int values_per_thread = unsupported_pack_factor<4>() * 2;
            consume_count<values_per_thread>(output);
            """,
            id="unsupported-helper-body",
        ),
    ],
)
def test_preprocessor_rejects_unproven_constexpr_local_template_arguments(
    function_body,
):
    code = (
        """
        template <int PackBits, int Bits>
        constexpr int get_pack_factor() {
            return PackBits / Bits;
        }

        template <int Bits>
        constexpr int unsupported_pack_factor() {
            int factor = 32 / Bits;
            return factor;
        }

        template <int Count>
        void consume_count(device int* output) {
            output[0] = Count;
        }

        kernel void unresolved_count(
            device int* output [[buffer(0)]],
            int runtime_count [[threads_per_grid]]) {
        """
        + function_body
        + """
        }
        """
    )

    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        MetalPreprocessor().preprocess(code)

    error = exc_info.value
    assert error.requested_signature == "consume_count<values_per_thread>"
    assert error.unresolved_local_constants == ("values_per_thread",)
    assert error.source_location is not None


@pytest.mark.parametrize(
    ("function_source", "constant_name", "expected_line"),
    [
        (
            """
            void runtime(int input) {
                int WM = input;
                Block<WM> runtime_value;
            }
            """,
            "WM",
            13,
        ),
        (
            """
            void unsupported_call(int input) {
                constexpr int Width = choose_width(input);
                Block<Width> call_value;
            }
            """,
            "Width",
            13,
        ),
        (
            """
            void cyclic() {
                constexpr int First = Second;
                constexpr int Second = First;
                Block<First> cycle;
            }
            """,
            "First",
            14,
        ),
    ],
)
def test_preprocessor_reports_unproven_function_local_constants(
    function_source, constant_name, expected_line
):
    code = """
    template <int N>
    struct Block {
        int values[N];
    };

    constexpr int choose_width(int input) {
        return 2 * input;
    }
    """ + function_source

    with pytest.raises(MetalTemplateSpecializationError) as caught:
        MetalPreprocessor().preprocess(code)

    error = caught.value
    assert "function-local constant" in str(error)
    assert error.requested_signature == f"Block<{constant_name}>"
    assert error.unresolved_local_constants == (constant_name,)
    assert error.nested_struct_name == "Block"
    assert error.source_location["line"] == expected_line


def test_preprocessor_resolves_struct_alias_in_static_constant_initializer():
    code = """
    template <typename T>
    struct Base {
        static constexpr int count = 2;
    };

    template <typename T>
    struct Tile {
        using Fragment = Base<T>;
        static constexpr int count = Fragment::count;
    };

    Tile<float> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Base_float" in output
    assert "struct Tile_float" in output
    assert "static constexpr int count = Base_float::count;" in output
    assert output.count("Fragment::count") == 1


def test_preprocessor_matches_cv_qualified_full_struct_specialization():
    code = """
    template <typename T>
    struct Trait {
        T value;
    };

    template <>
    struct Trait<float const> {
        int value;
    };

    Trait<const float> specialized;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Trait_const_float specialized;" in output
    assert re.search(r"struct Trait_const_float \{\s*int value;\s*\}", output)


def test_preprocessor_selects_partial_struct_specialization_by_fixed_argument():
    code = """
    template <int Rows> struct Tile { float values[Rows]; };

    template <typename T, typename U, int Rows>
    struct Trait {
        static constexpr int tile_rows = Rows / 2;
        Tile<tile_rows> tile;
        T value;
    };

    template <typename U, int Rows>
    struct Trait<bool, U, Rows> {
        int value;
    };

    Trait<bool, half, 8> specialized;
    Trait<float, half, 8> primary;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Trait_bool_half_8 specialized;" in output
    assert "struct Trait_bool_half_8 {\n        int value;\n    };" in output
    assert "Trait_float_half_8 primary;" in output
    assert "struct Trait_float_half_8" in output
    assert "Tile_4 tile;" in output


def test_preprocessor_materializes_unique_partial_for_static_member_owner():
    code = """
    template <typename T, int Rows>
    struct Trait {
        static constexpr int count = Rows;
    };

    template <typename T>
    struct Trait<T, 8> {
        static constexpr int count = 2;
    };

    int count() {
        return Trait<float, 8>::count;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Trait_float_8 {" in output
    assert "struct Trait_float_8<float, 8>" not in output
    assert "return Trait_float_8::count;" in output


def test_preprocessor_resolves_scalar_alias_from_selected_partial_specialization():
    code = """
    template <bool Select, typename A, typename B>
    struct ConditionalType {
        using type = B;
    };

    template <typename A, typename B>
    struct ConditionalType<true, A, B> {
        using type = A;
    };

    template <int Bits>
    [[kernel]] void select_word(device uint* out [[buffer(0)]]) {
        constexpr int power_of_two = (Bits & (Bits - 1)) == 0;
        using W_T =
            typename ConditionalType<power_of_two, uint, uchar>::type;
        W_T value = W_T(Bits);
        out[0] = uint(value);
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("select_word_pow2", select_word, 4)
    instantiate_kernel("select_word_non_pow2", select_word, 3)
    """

    output = MetalPreprocessor().preprocess(code)

    assert len(re.findall(r"using\s+W_T\s*=\s*uint\s*;", output)) == 1
    assert len(re.findall(r"using\s+W_T\s*=\s*uchar\s*;", output)) == 1
    assert "typename ConditionalType_" not in output
    assert "struct ConditionalType_1_uint_uchar" not in output
    assert "struct ConditionalType_0_uint_uchar" not in output


@pytest.mark.parametrize(
    "prefix, body, visible",
    [
        ("using namespace metal;", "", True),
        ("using namespace ::metal;", "using value = metal::remove_cv_t<int>;", True),
        ("namespace M { using namespace metal; }", "", False),
        ("// using namespace metal;\n", "using value = remove_cv_t<int>;", False),
    ],
)
def test_remove_cv_visibility_skips_unrelated_templates(
    monkeypatch, prefix, body, visible
):
    preprocessor = MetalPreprocessor()
    calls = []
    original = preprocessor._find_matching_template_param_angle

    def counted(*args, **kwargs):
        calls.append(args[1])
        return original(*args, **kwargs)

    monkeypatch.setattr(preprocessor, "_find_matching_template_param_angle", counted)
    source = (
        prefix
        + "\n"
        + body
        + "\n".join(
            f"template<class T> struct Box{index} {{ T value; }};"
            for index in range(40)
        )
    )
    assert preprocessor._metal_unqualified_remove_cv_t_available(source) is visible
    assert not calls


@pytest.mark.parametrize(
    "spelling, visible",
    [
        ("template<typename T> using /* alias */ remove_cv_t = T;", False),
        ("typedef unsigned int remove_cv_t;", False),
        ("struct remove_cv_t {};", False),
        ("/* template<class T> using remove_cv_t = T; */", True),
        ('const char* s = "using remove_cv_t = int;";', True),
    ],
)
def test_remove_cv_visibility_keeps_real_shadows(spelling, visible):
    preprocessor = MetalPreprocessor()
    source = "using namespace metal;\n" + spelling
    assert preprocessor._metal_unqualified_remove_cv_t_available(source) is visible


def test_preprocessor_resolves_remove_cv_before_pointer_trait_specialization():
    code = """
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    struct pointer_element {};

    template <typename T>
    struct pointer_element<device T*> {
        using type = remove_cv_t<T>;
    };

    template <typename DstPtrType>
    [[kernel]] void copy_value(
        DstPtrType dst [[buffer(0)]],
        device const float* src [[buffer(1)]]) {
        using U =
            typename pointer_element<remove_cv_t<DstPtrType>>::type;
        dst[0] = static_cast<U>(src[0]);
    }

    #define instantiate_kernel(name, func, ...) template [[host_name(name)]] [[kernel]] decltype(func<__VA_ARGS__>) func<__VA_ARGS__>;
    instantiate_kernel("copy_value_float", copy_value, device float*)
    """

    output = MetalPreprocessor().preprocess(code)

    assert re.search(r"using\s+U\s*=\s*float\s*;", output)
    assert "static_cast<U>(src[0])" in output
    assert "pointer_element_remove_cv_t_device_float" not in output


def test_preprocessor_resolves_qualified_remove_cv_in_template_trait():
    code = """
    template <typename T>
    struct Trait { using type = int; };

    template <typename T>
    struct Trait<device T*> { using type = metal::remove_cv_t<T>; };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename Trait<metal::remove_cv_t<device const float*>>::type",
            traits,
        )
        == "float"
    )


def test_preprocessor_does_not_assume_shadowed_remove_cv_is_metal_alias():
    code = """
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    struct Wrapper {};

    template <typename T>
    using remove_cv_t = Wrapper<T>;

    template <typename T>
    struct pointer_element {};

    template <typename T>
    struct pointer_element<device T*> { using type = T; };

    using U =
        typename pointer_element<remove_cv_t<device float*>>::type;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using U = float;" not in output
    assert "pointer_element_remove_cv_t_device_float" in output


def test_preprocessor_does_not_assume_shadowing_remove_cv_class_is_metal_alias():
    code = """
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    struct remove_cv_t {};

    template <typename T>
    struct pointer_element {};

    template <typename T>
    struct pointer_element<device T*> { using type = T; };

    using U =
        typename pointer_element<remove_cv_t<device float*>>::type;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using U = float;" not in output
    assert "pointer_element_remove_cv_t_device_float" in output


def test_preprocessor_resolves_file_alias_before_partial_specialization():
    code = """
    template <typename T>
    struct Wrapper {};

    using HalfWrapper = Wrapper<half>;

    template <typename T>
    struct StorageTraits {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<Wrapper<T>> {
        using scalar_type = T;
    };

    using Scalar = typename StorageTraits<HalfWrapper>::scalar_type;
    Scalar value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using Scalar = half;" in output
    assert "StorageTraits_HalfWrapper" not in output


def test_preprocessor_matches_partial_specialization_through_materialized_alias():
    code = """
    template <typename T>
    struct Complex {
        T real;
        T imag;
    };

    using ComplexHalf = Complex<half>;

    template <typename T>
    struct StorageTraits {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<Complex<T>> {
        using scalar_type = T;
    };

    using Scalar = typename StorageTraits<ComplexHalf>::scalar_type;
    Scalar value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using Scalar = half;" in output
    assert "StorageTraits_ComplexHalf" not in output


def test_preprocessor_matches_partial_specialization_spelled_with_an_alias():
    code = """
    template <typename T>
    struct Complex {
        T real;
        T imag;
    };

    using ComplexFloat = Complex<float>;

    template <typename T, int N>
    struct Block {
        T values[N];
    };

    template <int N>
    struct Block<ComplexFloat, N> {
        float real[N];
        float imag[N];
    };

    template <typename N>
    struct Shadow {
        int value;
    };

    template <typename ComplexFloat>
    struct Shadow<Block<ComplexFloat, 1>> {
        ComplexFloat value;
    };

    Block<Complex<float>, 2> split;
    Block<ComplexFloat, 4> aliased;
    Block<float, 2> plain;
    Shadow<Block<half, 1>> shadowed;
    """

    output = MetalPreprocessor().preprocess(code)

    # The pattern names Complex<float> through its alias, so both spellings
    # select the partial specialization rather than the primary's body.
    assert "Block_Complex_float_2 split;" in output
    assert "Block_ComplexFloat_4 aliased;" in output
    assert "struct Block_Complex_float_2 {\n        float real[2];" in output
    assert "struct Block_ComplexFloat_4 {\n        float real[4];" in output
    assert "ComplexFloat values" not in output
    assert "Complex_float values" not in output
    assert "Block_float_2 plain;" in output
    assert "struct Block_float_2" in output
    # A template parameter shadows the alias inside its own specialization.
    assert "Shadow_Block_half_1 shadowed;" in output
    assert "struct Shadow_Block_half_1 {\n        half value;" in output


def test_preprocessor_resolves_struct_alias_in_nested_method_parameter_template():
    code = """
    template <typename T>
    struct Packed {
        T value;
    };

    template <typename T>
    struct Reader {
        using scalar_type = T;

        T read(Packed<scalar_type> value) {
            return value.value;
        }

        int shadowed() {
            using scalar_type = int;
            Packed<scalar_type> value;
            return value.value;
        }
    };

    Reader<half> reader;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Packed_half" in output
    assert "struct Packed_int" in output
    assert "Packed_scalar_type" not in output
    assert "Packed_half value" in output
    assert "Packed_int value" in output


def test_preprocessor_canonicalizes_vector_partial_specialization_arguments():
    code = """
    template <typename T>
    struct StorageTraits {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<metal::vec<T, 2>> {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<vec<T, 3>> {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<vec<T, 4>> {
        using scalar_type = T;
    };

    using FloatScalar = typename StorageTraits<float2>::scalar_type;
    using HalfScalar = typename StorageTraits<half4>::scalar_type;
    using UIntScalar = typename StorageTraits<uint3>::scalar_type;
    using IntScalar = typename StorageTraits<int>::scalar_type;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using FloatScalar = float;" in output
    assert "using HalfScalar = half;" in output
    assert "using UIntScalar = uint;" in output
    assert "using IntScalar = int;" in output


def test_preprocessor_materializes_template_through_qualified_struct_alias():
    code = """
    template <typename T>
    struct Box {
        T value;
    };

    struct Traits {
        using scalar_type = float;
    };

    Box<typename Traits::scalar_type> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Box_float" in output
    assert "Box_float value;" in output
    assert "typename Traits::scalar_type" not in output


def test_preprocessor_materializes_template_through_specialized_owner_alias():
    code = """
    template <typename T>
    struct Box {
        T value;
    };

    template <typename T>
    struct Traits {
        using scalar_type = T;
    };

    Box<typename Traits<float>::scalar_type> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Box_float" in output
    assert "Box_float value;" in output
    assert "Box_typename_Traits_float_scalar_type" not in output
    assert "typename Traits<float>::scalar_type" not in output


def test_preprocessor_materializes_template_through_nested_owner_aliases():
    code = """
    template <typename T>
    struct Complex {
        T real;
        T imag;
    };

    template <typename T>
    struct StorageTraits {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<vec<T, 2>> {
        using scalar_type = T;
    };

    template <typename In, typename Out>
    struct IOTypeTraits {
        using scalar_type = typename StorageTraits<In>::scalar_type;
    };

    Complex<typename IOTypeTraits<float2, float2>::scalar_type> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Complex_float" in output
    assert "Complex_float value;" in output
    assert "Complex_StorageTraits_float2_scalar_type" not in output
    assert "IOTypeTraits<float2, float2>::scalar_type" not in output
    assert "StorageTraits<float2>::scalar_type" not in output


def test_preprocessor_resolves_local_alias_before_struct_materialization():
    code = """
    template <typename T>
    struct Complex {
        T real;
        T imag;
    };

    template <typename T>
    struct StorageTraits {
        using scalar_type = T;
    };

    template <typename T>
    struct StorageTraits<vec<T, 2>> {
        using scalar_type = T;
    };

    kernel void materialize_local_alias(device float* out [[buffer(0)]]) {
        using scalar_type = typename StorageTraits<float2>::scalar_type;
        Complex<scalar_type> value;
        out[0] = value.real;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct Complex_float" in output
    assert "Complex_float value;" in output
    assert "Complex_StorageTraits_float2_scalar_type" not in output


def test_preprocessor_deduces_partial_struct_specialization_pattern():
    code = """
    template <typename T>
    struct Trait {
        T value;
    };

    template <typename T>
    struct Trait<T*> {
        T pointed_value;
    };

    Trait<float*> specialized;
    Trait<float> primary;
    """

    output = MetalPreprocessor().preprocess(code)

    # Trait<float*> selects Trait<T*> with T = float; the primary's Trait<float> takes the next free name.
    assert "Trait_float specialized;" in output
    assert "struct Trait_float {\n        float pointed_value;" in output
    assert "Trait_float_2 primary;" in output
    assert "struct Trait_float_2 {\n        float value;" in output


def test_preprocessor_matches_cv_qualified_partial_struct_specialization():
    code = """
    template <typename T>
    struct Trait {
        T value;
    };

    template <typename T>
    struct Trait<T const> {
        int value;
    };

    Trait<const float> specialized;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Trait_const_float specialized;" in output
    assert "struct Trait_const_float {\n        int value;" in output


def test_preprocessor_merges_nested_static_constant_contexts():
    code = """
    template <int Width>
    struct Box {
        float values[Width];
    };

    struct Outer {
        static constexpr int width = 4;

        struct Inner {
            static constexpr int unrelated = 1;
            Box<width> box;
        };
    };
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Box_4 box;" in output
    assert "struct Box_4" in output
    assert "Box_width" not in output


def test_preprocessor_prunes_unreferenced_materialized_struct_templates():
    code = """
    template <int Rows>
    struct Tile {
        float values[Rows];
    };

    template <typename T, int Rows>
    struct Layout {
        Tile<Rows> tile;
        T value;
    };

    Layout<float, 4> layout;
    """
    preprocessor = MetalPreprocessor()

    materialized = preprocessor._materialize_explicit_template_struct_instantiations(
        code
    )
    output = preprocessor._prune_unreferenced_template_struct_declarations(materialized)

    assert "template <" not in output
    assert "struct Layout_float_4" in output
    assert "struct Tile_4" in output


def test_preprocessor_keeps_struct_templates_with_unresolved_specialization_use():
    code = """
    template <typename T>
    struct Trait {
        T value;
    };

    template <typename T>
    struct Trait<T*> {
        T pointed_value;
    };

    Trait<float*> specialized;
    """
    preprocessor = MetalPreprocessor()

    materialized = preprocessor._materialize_explicit_template_struct_instantiations(
        code, allow_partial_object_specializations=False
    )
    output = preprocessor._prune_unreferenced_template_struct_declarations(materialized)

    assert "template <typename T>" in output
    assert "struct Trait<T*>" in output
    assert "Trait<float*> specialized;" in output


def test_preprocessor_struct_materializer_ignores_non_template_structs():
    # Non-template structs are untouched; the materializer only rewrites concrete
    # references to struct templates.
    code = """
    struct Plain { float x; };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Plain p;
        p.x = out[i];
        out[i] = p.x;
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "struct Plain {" in output
    assert "Plain_" not in output


def test_preprocessor_lowers_method_with_elaborated_struct_return_type():
    code = """
    struct Result { int value; };

    struct Factory {
        struct Result make() {
            Result result;
            result.value = 4;
            return result;
        }
    };

    Factory factory;
    Result result = factory.make();
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Result Factory__make(thread Factory& self [[maybe_unused]])" in output
    assert "Result result = Factory__make(factory);" in output
    assert "factory.make()" not in output


def test_preprocessor_lowers_instance_method_with_member_reference():
    # CrossGL structs are data-only, so an instance member function is lowered to
    # a free function taking the receiver `self` by reference, and bare references
    # to the struct's data members inside the body are rewritten to `self.member`.
    code = """
    struct Adder { float bias; float add(float a, float b){ return a + b + bias; } };

    [[kernel]] void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Adder adder;
        adder.bias = 1.0;
        out[i] = adder.add(in[i], 2.0);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    # The struct keeps only its data member; the method is gone from the struct.
    assert "struct Adder { float bias;" in output
    assert "float add(" not in output.split("struct Adder")[1].split("}")[0]
    # The method is re-emitted as a free function with a mutable `self` receiver
    # and the member reference qualified.
    assert "float Adder__add(thread Adder& self, float a, float b)" in output
    assert "a + b + self.bias" in output
    # The call site is rewritten to pass the receiver as the first argument.
    assert "Adder__add(adder, in[i], 2.0)" in output
    # A bare data-member access is left untouched.
    assert "adder.bias = 1.0;" in output
    # No dangling method call survives.
    assert "adder.add(" not in output


def test_preprocessor_lowers_brace_initialized_member_references():
    code = """
    struct Counter {
        int dim;
        int offset{0};
        uint index{0};

        void advance() {
            index++;
            offset = int(index) + dim;
        }

        int location() { return offset; }
    };
    """
    preprocessor = MetalPreprocessor()
    definitions = preprocessor._find_concrete_struct_definitions(code)

    assert len(definitions) == 1
    counter = definitions[0]
    assert counter.data_member_names == {"dim", "offset", "index"}
    assert counter.data_member_types == {
        "dim": "int",
        "offset": "int",
        "index": "uint",
    }
    assert [
        (member.name, member.default, member.initializer_style)
        for member in counter.data_members
    ] == [
        ("dim", None, "="),
        ("offset", "0", "direct-list"),
        ("index", "0", "direct-list"),
    ]

    output = preprocessor.preprocess(code)

    assert "self.index++;" in output
    assert "self.offset = int(self.index) + self.dim;" in output
    assert "return self.offset;" in output
    assert "int offset{0};" in output
    assert "uint index{0};" in output


def test_preprocessor_scoped_partial_object_materialization_requires_unique_match():
    unique = """
    template <typename T, int Width, bool Active>
    struct Selector { T primary; };

    template <typename T>
    struct Selector<T, 1, true> { T selected{0}; };

    Selector<int, 1, true> value;
    """
    preprocessor = MetalPreprocessor()

    unscoped_output = preprocessor._materialize_explicit_template_struct_instantiations(
        unique,
        allow_partial_object_specializations=False,
    )
    assert "Selector<int, 1, true> value;" in unscoped_output
    assert "struct Selector_int_1_true" not in unscoped_output

    default_output = preprocessor._materialize_explicit_template_struct_instantiations(
        unique
    )
    assert "struct Selector_int_1_true" in default_output
    assert "int selected{0};" in default_output
    assert "Selector_int_1_true value;" in default_output

    ambiguous = """
    template <typename T, int Width, bool Active>
    struct Selector { T primary; };

    template <typename T, bool Active>
    struct Selector<T, 1, Active> { T row; };

    template <typename T, int Width>
    struct Selector<T, Width, true> { T active; };

    Selector<int, 1, true> value;
    """
    # Neither partial specialization is more specialized ([temp.spec.partial.order]), so C++ rejects the
    # template-id and so does the materializer instead of keeping the template spelling.
    with pytest.raises(MetalTemplateSpecializationError, match="is ambiguous"):
        preprocessor._materialize_explicit_template_struct_instantiations(
            ambiguous,
            allow_partial_object_specializations=True,
        )


def test_preprocessor_mutating_method_uses_mutable_receiver_reference():
    code = """
    struct NestedState { int value; };

    struct State {
        int scalar;
        int values[2];
        NestedState nested;

        void mutate(int amount) {
            scalar += amount;
            values[1] = amount;
            nested.value += amount;
        }
    };

    void apply(thread State& state) {
        state.mutate(3);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void State__mutate(thread State& self, int amount)" in output
    assert "self.scalar += amount;" in output
    assert "self.values[1] = amount;" in output
    assert "self.nested.value += amount;" in output
    assert "State__mutate(state, 3);" in output


def test_preprocessor_const_method_receiver_is_read_only():
    code = """
    struct State {
        int value;
        int read() const { return value; }
    };

    int inspect(thread const State& state) {
        return state.read();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "int State__read(thread const State& self)" in output
    assert "return State__read(state);" in output
    assert "State__read(thread State& self)" not in output


def test_preprocessor_inlines_direct_reference_accessor_as_original_storage():
    code = """
    struct State {
        int scalar;
        int values[4];
        thread int& current() { return scalar; }
        thread int& element(int index) { return values[index]; }
        int read(int index) { return element(index); }
    };

    void mutate(thread int& value);
    void assign(thread State& state, int index) {
        state.current() = 9;
        state.element(index) += 2;
        ++state.element(index);
        mutate(state.element(index));
        thread int* address = &state.element(index);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "State__element" not in output
    assert "State__current" not in output
    assert "state.scalar = 9;" in output
    assert "state.values[(index)] += 2;" in output
    assert "++state.values[(index)];" in output
    assert "mutate(state.values[(index)]);" in output
    assert "thread int* address = &state.values[(index)];" in output
    assert "return self.values[(index)];" in output


def test_preprocessor_inlines_implicit_reference_accessor_in_helper_argument():
    code = """
    struct Fragment {
        float lanes[2];
    };

    struct FragmentOps {
        static void store(const thread Fragment& fragment, device float* output) {
            output[0] = fragment.lanes[0];
        }
    };

    struct Tile {
        Fragment val_frags[4];
        thread Fragment& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread Fragment& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
        void store(short i, short j, device float* output) const {
            FragmentOps::store(frag_at(i, j), output);
        }
    };

    void run(thread Tile& tile, device float* output) {
        tile.store(0, 1, output);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "FragmentOps__store(self.val_frags[(i) * 2 + (j)], output);" in output
    assert "frag_at(i, j)" not in output
    assert "Tile__frag_at" not in output


def test_preprocessor_rejects_unsafe_implicit_reference_accessor_argument():
    code = """
    struct Fragment {
        float lanes[2];
    };

    struct FragmentOps {
        static void store(thread Fragment& fragment, device float* output) {
            output[0] = fragment.lanes[0];
        }
    };

    struct Tile {
        Fragment val_frags[4];
        thread Fragment& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        void store(short i, short j, device float* output) {
            FragmentOps::store(frag_at(i++, j), output);
        }
    };

    void run(thread Tile& tile, device float* output) {
        tile.store(0, 1, output);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.reference-return",)
    assert error.struct_name == "Tile"
    assert error.method_name == "frag_at"
    assert error.requested_signature == "Tile::frag_at(i++, j)"
    assert error.reason == "reference-return-identity-unsupported"
    assert "preserving the returned lvalue identity" in str(error)


def test_preprocessor_inlines_implicit_reference_accessor_before_template_deduction():
    code = """
    template <int N>
    struct Int {};

    struct FragmentOps {
        template <typename SrcPtrType, typename Stride>
        static void load(thread float2& dst, SrcPtrType src, Stride stride) {
            dst[0] = src[0 * stride];
        }
    };

    struct Tile {
        float2 val_frags[4];
        thread float2& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread float2& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
        void load(threadgroup float* src, short i, short j) {
            FragmentOps::load(
                frag_at(i, j), &(src[i * 2 + j]), Int<1>{});
        }
    };

    kernel void run(threadgroup float* src [[threadgroup(0)]]) {
        Tile tile;
        tile.load(src, 0, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "frag_at(i, j)" not in output
    assert "Tile__frag_at" not in output
    assert (
        "FragmentOps__load__threadgroup_float_ptr_Int_1("
        "self.val_frags[(i) * 2 + (j)], &(src[i * 2 + j]), Int_1{})" in output
    )


def test_preprocessor_rejects_side_effecting_reference_accessor_before_deduction():
    code = """
    struct FragmentOps {
        template <typename SrcPtrType>
        static void load(thread float2& dst, SrcPtrType src) {
            dst[0] = src[0];
        }
    };

    struct Tile {
        float2 val_frags[4];
        thread float2& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        void load(threadgroup float* src, short i, short j) {
            FragmentOps::load(frag_at(i++, j), &(src[0]));
        }
    };
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.missing_capabilities == ("struct.reference-return",)
    assert error.struct_name == "Tile"
    assert error.method_name == "frag_at"
    assert error.requested_signature == "Tile::frag_at(i++, j)"
    assert error.reason == "reference-return-identity-unsupported"


def test_preprocessor_rematerializes_parenthesized_integral_constant_parameters():
    code = """
    template <int N>
    struct Int {
        static constexpr int value = N;
    };

    struct FragmentOps {
        template <int Ld, int Sd>
        static void load(thread float2& dst, Int<Ld>, Int<Sd>) {
            dst[0] += Ld + Sd;
        }
    };

    void retain_canonical_types(thread Int<36>& ld, thread Int<1>& sd) {
        (void)ld;
        (void)sd;
    }

    kernel void run(device float* out [[buffer(0)]]) {
        float2 value = 0.0f;
        FragmentOps::load(value, Int<(36)>{}, Int<((1))>{});
        out[0] = value[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Int<" not in output
    assert output.count("struct Int_36") == 1
    assert output.count("struct Int_1") == 1
    assert "FragmentOps__load__36_1(" in output
    assert "thread float2& dst, Int_36, Int_1" in output


@pytest.mark.parametrize(
    "alias_declarations",
    [
        pytest.param(
            "using tile_alias = Tile;\nusing tile_type = tile_alias;",
            id="using-chain",
        ),
        pytest.param(
            "typedef Tile tile_alias;\ntypedef tile_alias tile_type;",
            id="typedef-chain",
        ),
    ],
)
def test_preprocessor_inlines_direct_reference_accessor_through_alias_chain(
    alias_declarations,
):
    code = f"""
    struct Fragment {{ float lanes[2]; }};

    struct Tile {{
        using frag_type = Fragment;
        frag_type val_frags[4];
        thread frag_type& frag_at(short i, short j) {{
            return val_frags[i * 2 + j];
        }}
        const thread frag_type& frag_at(short i, short j) const {{
            return val_frags[i * 2 + j];
        }}
    }};

    {alias_declarations}
    void assign(thread tile_type& tile, short i, short j) {{
        tile.frag_at(i, j).lanes[0] = 1.0f;
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert "tile.val_frags[(i) * 2 + (j)].lanes[0] = 1.0f;" in output
    assert "tile.frag_at(" not in output
    assert "Tile__frag_at" not in output


def test_preprocessor_inlines_const_reference_accessor_through_alias_chain():
    code = """
    struct Fragment { float lanes[2]; };

    struct Tile {
        using frag_type = Fragment;
        frag_type val_frags[4];
        thread frag_type& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread frag_type& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
    };

    using tile_alias = Tile;
    using tile_type = tile_alias;
    float inspect(thread const tile_type& tile, short i, short j) {
        float result = tile.frag_at(i, j).lanes[0];
        return result;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float result = tile.val_frags[(i) * 2 + (j)].lanes[0];" in output
    assert "tile.frag_at(" not in output
    assert "Tile__frag_at" not in output


def test_preprocessor_constant_reference_accessor_receiver_fails_closed():
    code = """
    struct Fragment { float lanes[2]; };

    struct Tile {
        using frag_type = Fragment;
        frag_type val_frags[4];
        thread frag_type& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread frag_type& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
    };

    using tile_alias = Tile;
    using tile_type = tile_alias;
    float inspect(constant tile_type& tile, short i, short j) {
        float result = tile.frag_at(i, j).lanes[0];
        return result;
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.reference-return",)
    assert error.struct_name == "Tile"
    assert error.method_name == "frag_at"
    assert error.requested_signature == "Tile::frag_at(i, j)"
    assert error.reason == "reference-return-identity-unsupported"
    assert "preserving the returned lvalue identity" in str(error)
    assert error.source_location["length"] > 0


def test_preprocessor_substitutes_nested_const_reference_alias_uses():
    code = """
    struct Tile {
        float2 val_frags[4];
        thread float2& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread float2& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
    };

    struct StoreLoop {
        Tile Ctile;
        void store(short i, short j, device float* output) const {
            thread const auto& accum = Ctile.frag_at(i, j);
            for (short k = 0; k < 2; ++k) {
                output[k] = accum[k];
            }
        }
    };

    void run(thread const StoreLoop& loop, device float* output) {
        loop.store(0, 1, output);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "const auto& accum" not in output
    assert "frag_at(i, j)" not in output
    assert "output[k] = self.Ctile.val_frags[(i) * 2 + (j)][k];" in output


def _nested_const_reference_alias_source(
    *,
    accessor_arguments="i, j",
    alias_lifetime="output[0] = accum[0];",
    alias_setup="",
    accessor_declarations=None,
    supporting_declarations="",
    tile_member="Tile Ctile;",
    accessor_receiver="Ctile",
):
    if accessor_declarations is None:
        accessor_declarations = """
        thread float2& frag_at(short i, short j) {
            return val_frags[i * 2 + j];
        }
        const thread float2& frag_at(short i, short j) const {
            return val_frags[i * 2 + j];
        }
        """
    accessor_call = (
        f"{accessor_receiver}frag_at"
        if accessor_receiver.endswith("->")
        else f"{accessor_receiver}.frag_at"
    )
    return f"""
    struct Tile {{
        float2 val_frags[4];
        {accessor_declarations}
    }};
    struct TileCarrier {{ thread Tile* tile; }};
    {supporting_declarations}
    struct StoreLoop {{
        {tile_member}
        void store(short i, short j, device float* output) const {{
            {alias_setup}
            thread const auto& accum =
                {accessor_call}({accessor_arguments});
            {alias_lifetime}
        }}
    }};
    void run(thread const StoreLoop& loop, device float* output) {{
        loop.store(0, 1, output);
    }}
    """


def test_preprocessor_substitutes_nested_const_reference_alias_through_value_chain():
    code = _nested_const_reference_alias_source(
        supporting_declarations="struct TileLayer { Tile tile; };",
        tile_member="TileLayer layer;",
        accessor_receiver="layer.tile",
        alias_lifetime="""
        output[0] = accum[0];
        output[1] = accum[1];
        """,
    )

    output = MetalPreprocessor().preprocess(code)

    assert "const auto& accum" not in output
    assert "layer.tile.frag_at(i, j)" not in output
    assert "output[0] = self.layer.tile.val_frags[(i) * 2 + (j)][0];" in output
    assert "output[1] = self.layer.tile.val_frags[(i) * 2 + (j)][1];" in output


def test_preprocessor_substitutes_sequential_nested_const_reference_aliases():
    code = _nested_const_reference_alias_source(
        alias_lifetime="""
        thread const auto& alternate = Ctile.frag_at(j, i);
        output[0] = accum[0];
        output[1] = alternate[1];
        """,
    )

    output = MetalPreprocessor().preprocess(code)

    assert "const auto& accum" not in output
    assert "const auto& alternate" not in output
    assert "output[0] = self.Ctile.val_frags[(i) * 2 + (j)][0];" in output
    assert "output[1] = self.Ctile.val_frags[(j) * 2 + (i)][1];" in output


@pytest.mark.parametrize(
    "code",
    [
        pytest.param(
            _nested_const_reference_alias_source(
                tile_member="TileCarrier carrier;",
                accessor_receiver="carrier.tile->",
            ),
            id="pointer-traversal",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                accessor_declarations="""
                const thread float2& frag_at(short i, short j) const {
                    return val_frags[i * 2 + j];
                }
                const thread float2& frag_at(int i, int j) const {
                    return val_frags[i * 2 + j];
                }
                """,
            ),
            id="ambiguous-overload",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime="""
                {
                    float2 accum = float2(0.0f);
                    output[0] = accum[0];
                }
                """,
            ),
            id="shadowed-alias",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime="thread const float2* escaped = &accum;",
            ),
            id="reference-escape",
        ),
        pytest.param(
            _nested_const_reference_alias_source(accessor_arguments="i++, j"),
            id="side-effectful-argument",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime="i += 1; output[0] = accum[0];",
            ),
            id="captured-index-mutation",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime=(
                    "thread short& index_alias = i; "
                    "index_alias += 1; output[0] = accum[0];"
                ),
            ),
            id="captured-index-reference",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime="""
                {
                    short i = 0;
                    output[0] = accum[0];
                }
                """,
            ),
            id="captured-index-shadow",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_setup="thread short& index_alias = i;",
                alias_lifetime="index_alias += 1; output[0] = accum[0];",
            ),
            id="preexisting-captured-index-reference",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                accessor_arguments="index.row, j",
                alias_setup="Index index{ i };",
                alias_lifetime="index.row += 1; output[0] = accum[0];",
                supporting_declarations="struct Index { short row; };",
            ),
            id="captured-index-member-mutation",
        ),
        pytest.param(
            _nested_const_reference_alias_source(
                alias_lifetime="bump(i); output[0] = accum[0];",
                supporting_declarations="void bump(thread short& value);",
            ),
            id="captured-index-reference-argument",
        ),
    ],
)
def test_preprocessor_nested_const_reference_alias_fails_closed(code):
    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.reference-return",)
    assert error.method_name == "frag_at"
    assert error.reason == "reference-return-identity-unsupported"
    assert "preserving the returned lvalue identity" in str(error)


def test_preprocessor_leaves_unknown_struct_member_calls_unchanged():
    code = """
    void invoke(thread ExternalState& state) {
        state.update();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "state.update();" in output


@pytest.mark.parametrize(
    ("code", "struct_name", "method_name", "signature", "return_type"),
    [
        pytest.param(
            """
            struct Leaf {
                int value;
                thread int& element() { return value; }
            };
            struct Holder { Leaf leaf; };
            void assign(thread Holder& holder) {
                thread int& escaped = holder.leaf.element();
            }
            """,
            "Leaf",
            "element",
            "Leaf::element()",
            "thread int&",
            id="nested-reference-escape",
        ),
        pytest.param(
            """
            struct State {
                int value;
                thread int& element() { return value; }
            };
            void assign(thread State* state) { state->element() = 1; }
            """,
            "State",
            "element",
            "State::element()",
            "thread int&",
            id="pointer-receiver",
        ),
        pytest.param(
            """
            struct State {
                static thread int& element(thread int& value) { return value; }
            };
            void assign(thread int& value) { State::element(value) = 1; }
            """,
            "State",
            "element",
            "State::element(value)",
            "thread int&",
            id="concrete-static",
        ),
        pytest.param(
            """
            struct State {
                template <typename T>
                thread T& element(thread T& value) { return value; }
            };
            void assign(thread State& state) {
                int value = 0;
                state.element(value) = 1;
            }
            """,
            "State",
            "element",
            "state.element(value)",
            "thread int&",
            id="template-member",
        ),
        pytest.param(
            """
            struct Select {
                thread int& operator()(thread int& value) { return value; }
            };
            void assign(thread int& value) { Select{}(value) = 1; }
            """,
            "Select",
            "operator()",
            "Select::operator()(value)",
            "thread int&",
            id="temporary-functor",
        ),
        pytest.param(
            """
            struct State {
                int value;
                thread int& operator()(int index) { return value; }
                int read() { return operator()(0); }
            };
            int inspect(thread State& state) { return state.read(); }
            """,
            "State",
            "operator()",
            "State::operator()(0)",
            "thread int&",
            id="internal-operator",
        ),
        pytest.param(
            """
            struct Index { int value; };
            struct State {
                int values[2];
                template <int I>
                thread int& element() { return values[I]; }
                int read() {
                    Index index;
                    return element<index.value>();
                }
            };
            int inspect(thread State& state) { return state.read(); }
            """,
            "State",
            "element",
            "State::element<index.value>()",
            "thread int&",
            id="runtime-value-template",
        ),
        pytest.param(
            """
            struct View {
                device int* values;
                View(device int* values_) : values(values_) {}
                device int& element(uint index) { return values[index]; }
            };
            kernel void assign(device int* values [[buffer(0)]]) {
                View view(values);
                view.element(0) = 1;
            }
            """,
            "View",
            "element",
            "View::element(0)",
            "device int&",
            id="promoted-receiver",
        ),
        pytest.param(
            """
            struct State {
                int values[2];
                thread int& element(int index) { return values[index]; }
            };
            void assign(thread State& state, int index) {
                state.element(index++) = 1;
            }
            """,
            "State",
            "element",
            "State::element(index++)",
            "thread int&",
            id="side-effectful-argument",
        ),
        pytest.param(
            """
            struct State {
                int values[2];
                thread int& element(int index) { return values[index]; }
            };
            void bind(thread State& state) {
                thread int& alias = state.element(0);
            }
            """,
            "State",
            "element",
            "State::element(0)",
            "thread int&",
            id="reference-binding",
        ),
        pytest.param(
            """
            struct State {
                int value;
                thread int& element() { return value; }
                const thread int& element() const { return value; }
            };
            const thread int& inspect(thread const State& state) { return state.element(); }
            """,
            "State",
            "element",
            "State::element()",
            "const thread int&",
            id="const-receiver",
        ),
        pytest.param(
            """
            struct State {
                int value;
                const thread int& element() { return value; }
            };
            int inspect(thread State& state) { return state.element(); }
            """,
            "State",
            "element",
            "State::element()",
            "const thread int&",
            id="const-reference-return",
        ),
        pytest.param(
            """
            struct State {
                int value;
                thread int& element() { return value; }
            };
            void assign(constant State& state) { state.element() = 1; }
            """,
            "State",
            "element",
            "State::element()",
            "thread int&",
            id="constant-address-space-receiver",
        ),
        pytest.param(
            """
            struct State {
                int values[2];
                thread int& element(int index) { return values[index]; }
                int element(float index) { return int(index); }
            };
            int inspect(thread State& state, float index) {
                return state.element(index);
            }
            """,
            "State",
            "element",
            "State::element(index)",
            "thread int&",
            id="same-arity-value-overload",
        ),
        pytest.param(
            """
            struct State {
                int values[2];
                thread int& element(int index) { return values[index]; }
                template <typename T>
                int element(T index) { return int(index); }
            };
            int inspect(thread State& state, float index) {
                return state.element(index);
            }
            """,
            "State",
            "element",
            "State::element(index)",
            "thread int&",
            id="same-arity-template-overload",
        ),
    ],
)
def test_preprocessor_called_reference_returning_paths_fail_closed(
    code, struct_name, method_name, signature, return_type
):
    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.reference-return",)
    assert error.struct_name == struct_name
    assert error.method_name == method_name
    assert error.requested_signature == signature
    assert error.reason == "reference-return-identity-unsupported"
    assert error.return_type == return_type
    assert error.suggested_action
    assert "preserving the returned lvalue identity" in str(error)
    assert error.source_location["length"] > 0


@pytest.mark.parametrize(
    ("method", "expected_helper"),
    [
        pytest.param(
            "thread int& element() { return value; }",
            None,
            id="concrete",
        ),
        pytest.param(
            "template <typename T> "
            "thread T& element(thread T& value) { return value; }",
            None,
            id="template",
        ),
    ],
)
def test_preprocessor_uncalled_reference_returning_declarations_are_accepted(
    method, expected_helper
):
    code = f"struct State {{ int value; {method} }};\nState state;\n"

    output = MetalPreprocessor().preprocess(code)

    assert "struct State { int value;" in output
    assert "State state;" in output
    if expected_helper is None:
        assert "State__element" not in output
    else:
        assert expected_helper in output


def test_preprocessor_lowers_static_method_without_self_parameter():
    # A static member function is lowered to a free function with NO `self`
    # parameter, and a qualified `S::m(args)` call becomes `S__m(args)`.
    code = """
    struct Maths { static float twice(float a){ return a * 2.0; } };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        out[i] = Maths::twice(out[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "float Maths__twice(float a)" in output
    # No `self` is introduced for a static method.
    assert re.search(r"\bMaths\s*(?:&\s*)?self\b", output) is None
    assert "Maths__twice(out[i])" in output
    assert "Maths::twice" not in output


def test_preprocessor_lowers_call_operator_functor():
    # An `operator()` functor is lowered to a free function named
    # `S__operator_call`, and a `var(args)` call where `var` has type S is
    # rewritten to `S__operator_call(var, args)`.
    code = """
    struct Sum { float operator()(float a, float b){ return a + b; } };

    [[kernel]] void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        out[i] = op(in[i], out[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__operator_call(thread Sum& self [[maybe_unused]], float a, float b)"
        in output
    )
    assert "Sum__operator_call(op, in[i], out[i])" in output


def test_preprocessor_keeps_function_local_call_operator_with_owner_type():
    code = """
    uint read_word() {
        struct LocalValue {
            uint operator()() { return 7; }
            uint value;
        };
        LocalValue local;
        return local();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct LocalValue" in output
    assert "uint operator()() { return 7; }" in output
    assert "return local();" in output
    assert "LocalValue__operator_call" not in output


def test_preprocessor_keeps_method_local_call_operator_with_owner_type():
    code = """
    struct Outer {
        uint read_word() {
            struct LocalValue {
                uint operator()() { return 7; }
                uint value;
            };
            LocalValue local;
            return local();
        }
    };
    """

    output = MetalPreprocessor().preprocess(code)

    assert "uint Outer__read_word(thread Outer& self [[maybe_unused]])" in output
    assert "struct LocalValue" in output
    assert "uint operator()() { return 7; }" in output
    assert "return local();" in output
    assert "LocalValue__operator_call" not in output


@pytest.mark.parametrize(
    "member_declaration",
    [
        pytest.param(
            "~Outer() { LOCAL_SETUP local(); }",
            id="destructor",
        ),
        pytest.param(
            "operator bool() { LOCAL_SETUP return local() != 0; }",
            id="conversion-operator",
        ),
        pytest.param(
            "bool operator==(thread const Outer& other) { "
            "LOCAL_SETUP return local() == other.value; }",
            id="comparison-operator",
        ),
    ],
)
def test_preprocessor_keeps_unlowered_member_local_call_operator_with_owner_type(
    member_declaration,
):
    local_setup = """
        struct LocalValue {
            uint operator()() { return 7; }
            uint value;
        };
        LocalValue local;
    """
    code = f"""
    struct Outer {{
        {member_declaration.replace("LOCAL_SETUP", local_setup)}
        uint ordinary() {{ return 1; }}
        uint value;
    }};
    """

    output = MetalPreprocessor().preprocess(code)

    assert "struct LocalValue" in output
    assert "uint operator()() { return 7; }" in output
    assert "LocalValue local;" in output
    assert "LocalValue__operator_call" not in output
    assert "uint Outer__ordinary(thread Outer& self [[maybe_unused]])" in output


def test_preprocessor_lowers_readonly_conversion_operator_chain():
    code = """
    struct ByteView {
        operator float16_t() thread {
            float16_t converted = float16_t(bits);
            return (bits ? -converted : converted);
        }

        operator float() thread {
            return static_cast<float>(this->operator float16_t());
        }

        uint8_t bits;
    };

    float decode(uint8_t x) {
        return float(*(thread ByteView*)(&x));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "operator float" not in output
    assert (
        "float16_t ByteView__operator_float16_t("
        "thread const ByteView& self)" in output
    )
    assert "float16_t converted = float16_t(self.bits);" in output
    assert "return (self.bits ? -converted : converted);" in output
    assert "float ByteView__operator_float(thread const ByteView& self)" in output
    assert "return static_cast<float>(ByteView__operator_float16_t(self));" in output
    assert "return ByteView__operator_float(*(thread ByteView*)(&x));" in output


def test_preprocessor_rewrites_readonly_conditional_alias_temporary_conversion():
    code = """
    struct Scale {
        operator float() thread {
            uint32_t out = bits == 0 ? 0x400000 : (bits << 23);
            return as_type<float>(out);
        }
        uint32_t bits;
    };

    float decode(float x) {
        constexpr bool use_scale = 32 == 32;
        using ScaleType = metal::conditional_t<use_scale, Scale, Scale>;
        return float(ScaleType(x));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float Scale__operator_float(thread const Scale& self)" in output
    assert "self.bits == 0" in output
    assert "return Scale__operator_float(ScaleType(x));" in output


@pytest.mark.parametrize("choice,owner", [("true", "First"), ("false", "Second")])
@pytest.mark.parametrize(
    "alias",
    [
        "metal::conditional_t<choice, First, Second>",
        "typename metal::conditional<choice, First, Second>::type",
    ],
)
@pytest.mark.parametrize("initializer", ["Value(x)", "Value{x}"])
def test_conversion_of_auto_alias_uses_concrete_lexical_type(
    choice, owner, alias, initializer
):
    code = f"""
    struct First {{ float value; operator float() const {{ return value + 1; }} }};
    struct Second {{ float value; operator float() const {{ return value + 2; }} }};
    float helper(float x) {{ auto item = First(x); return float(item); }}
    template<bool choice> float select(float x) {{
        using Base = {alias};
        using Value = Base;
        auto item = {initializer};
        auto copied = item;
        return float(copied);
    }}
    float run(float x) {{ return select<{choice}>(x) + helper(x); }}
    """
    output = MetalPreprocessor().preprocess(code)
    assert f"return {owner}__operator_float(copied);" in output
    assert "return First__operator_float(item);" in output


@pytest.mark.parametrize("space", ["device", "constant", "thread", "threadgroup"])
@pytest.mark.parametrize(
    "expression",
    [
        "((const SPACE Value*)data)[index++]",
        "((const SPACE Value*)(data + 3))[index]",
        "((const SPACE Value*)(&data[index]))[0]",
        "*(const SPACE Value*)(&data[index])",
    ],
)
def test_conversion_of_loaded_auto_alias_uses_lexical_type(space, expression):
    code = f"""
    struct First {{ uchar value; operator uint() const {{ return value + 1; }} }};
    struct Second {{ uchar value; operator uint() const {{ return value + 2; }} }};
    uint load(const {space} uchar* data, uint index) {{
        using Value = First;
        auto value = {expression.replace('SPACE', space)};
        {{ using Value = Second; return uint(value); }}
    }}
    """
    output = MetalPreprocessor().preprocess(code)
    assert "return First__operator_uint(value);" in output
    assert "return Second__operator_uint(value);" not in output


@pytest.mark.parametrize(
    "expression",
    [
        "*(Value*)data",
        "*(device thread Value*)data",
        "*(device Value**)data",
        "((device Value*)data + 1.0)[index]",
        "*(device Value*)(data) + unknown",
        "((device Value*)data)[]",
    ],
)
def test_pointer_cast_value_inference_rejects_unproven_shapes(expression):
    assert MetalPreprocessor()._infer_argument_type(expression, {}, {}) is None


@pytest.mark.parametrize(
    "expression", ["(device Value*)data + 1", "(device Value*)(data) + 1"]
)
def test_pointer_cast_type_does_not_consume_binary_tail(expression):
    assert MetalPreprocessor()._c_style_pointer_cast_type(expression) is None


def test_conversion_restores_auto_type_after_inner_scope():
    output = MetalPreprocessor().preprocess("""
    struct First { float value; operator float() const { return value + 1; } };
    struct Second { float value; operator float() const { return value + 2; } };
    float convert(float x) {
        auto item = First(x);
        float result = float(item);
        { auto item = Second(x); result += float(item); }
        return result + float(item);
    }
    """)
    assert "float result = First__operator_float(item);" in output
    assert "result += Second__operator_float(item);" in output
    assert "return result + First__operator_float(item);" in output


def test_unresolved_auto_initializer_shadows_an_older_conversion_binding():
    output = MetalPreprocessor().preprocess("""
    struct First { float value; operator float() const { return value; } };
    float first(float x) { auto item = First(x); return float(item); }
    float second() { auto item = unresolved(); return float(item); }
    """)
    assert output.count("return First__operator_float(item);") == 1
    assert "auto item = unresolved(); return float(item);" in output


def test_auto_value_type_does_not_escape_its_function_scope():
    code = "float first() { auto item = 1; return item; } float second() { return 0; }"
    preprocessor = MetalPreprocessor()
    declarations = {}
    preprocessor._collect_auto_local_variable_types(code, [], {}, declarations, {})
    assert (
        preprocessor._resolve_declared_type_at(
            declarations, "item", code.index("return item")
        )
        == "int"
    )
    assert (
        preprocessor._resolve_declared_type_at(
            declarations, "item", code.index("return 0")
        )
        is None
    )


@pytest.mark.parametrize(
    "body",
    [
        "bits += 1; return float(bits);",
        "mutate(bits); return float(bits);",
        "touch(); return float(bits);",
        "thread uint& alias = bits; alias += 1; return float(alias);",
    ],
)
def test_preprocessor_rejects_mutating_conversion_on_temporary(body):
    code = f"""
    void mutate(thread uint& value);

    struct Value {{
        void touch() thread;
        operator float() thread {{ {body} }}
        uint bits;
    }};

    float decode(uint x) {{
        return float(Value(x));
    }}
    """

    with pytest.raises(MetalStructMethodError) as exc_info:
        MetalPreprocessor().preprocess(code)

    diagnostic = exc_info.value
    assert diagnostic.reason == ("conversion-temporary-receiver-mutation-unsupported")
    assert diagnostic.missing_capabilities == ("metal.conversion-operator-temporary",)
    assert diagnostic.struct_name == "Value"


def test_preprocessor_preserves_mutating_conversion_on_named_receiver():
    code = """
    struct Value {
        operator float() thread {
            bits += 1;
            return float(bits);
        }
        uint bits;
    };

    float decode() {
        Value value;
        return float(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float Value__operator_float(thread Value& self)" in output
    assert "self.bits += 1;" in output
    assert "return Value__operator_float(value);" in output


@pytest.mark.parametrize(
    "declared", ["float2", "vec<float, 2>", "metal::vec<float, 2>"]
)
@pytest.mark.parametrize(
    "cast",
    [
        "static_cast<float2>",
        "static_cast<vec<float, 2>>",
        "float2",
        "vec<float, 2>",
        "metal::vec<float, 2>",
        "Pair",
        "static_cast<Pair>",
    ],
)
def test_preprocessor_selects_declared_vector_conversion(declared, cast):
    code = f"""
    using Pair = metal::vec<float, 2>;
    struct Components {{
        float base;
        operator {declared}() const {{ return float2(base + 1, base + 7); }}
    }};
    float2 convert(Components item) {{ return {cast}(item); }}
    """
    output = MetalPreprocessor().preprocess(code)
    helper = re.search(
        r"(Components__operator_\w+)\(thread const Components& self\)", output
    )
    assert helper is not None, output
    assert f"return {helper.group(1)}(item);" in output
    assert "self.base + 1" in output and "self.base + 7" in output


@pytest.mark.parametrize(
    "qualifiers,receiver",
    [("", "const thread"), ("device", "thread"), ("&", "temporary")],
)
def test_preprocessor_rejects_incompatible_vector_conversion_receiver(
    qualifiers, receiver
):
    value = "Components{1}" if receiver == "temporary" else "item"
    declaration = "" if receiver == "temporary" else f"{receiver} Components& item"
    code = f"""
    struct Components {{
        float base;
        operator float2() {qualifiers} {{ return float2(base + 1, base + 7); }}
    }};
    float2 convert({declaration}) {{ return static_cast<float2>({value}); }}
    """
    with pytest.raises(MetalStructMethodError) as exc_info:
        MetalPreprocessor().preprocess(code)
    error = exc_info.value
    assert error.reason == "conversion-operator-no-viable"
    assert error.candidate_signatures
    assert error.candidate_mismatches[0]["mismatches"]
    assert error.source_location


def test_preprocessor_vector_conversion_alias_uses_declaration_scope():
    code = """
    using Pair = float2;
    struct Components {
        float base;
        operator Pair() const { return Pair(base + 1, base + 7); }
    };
    float2 convert(Components item) {
        using Pair = int2;
        return static_cast<float2>(item);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "return Components__operator_Pair(item);" in output


def test_preprocessor_vector_conversion_prefers_receiver_qualifiers():
    code = """
    struct Components {
        float base;
        operator float2() { return float2(base + 1, base + 7); }
        operator float2() const { return float2(base + 3, base + 9); }
    };
    float2 first(Components item) { return static_cast<float2>(item); }
    float2 second(const Components item) { return static_cast<float2>(item); }
    """
    output = MetalPreprocessor().preprocess(code)
    calls = re.findall(r"return (Components__operator_\w+)\(item\);", output)
    assert len(calls) == 2 and calls[0] != calls[1], output


def test_preprocessor_rejects_ambiguous_vector_conversion_receiver():
    source = """
    struct Components {
        float base;
        operator float2() const { return float2(base + 1, base + 7); }
        operator float2() volatile { return float2(base + 3, base + 9); }
    };
    float2 convert(Components item) { return static_cast<float2>(item); }
    """
    with pytest.raises(MetalStructMethodError) as exc_info:
        MetalPreprocessor().preprocess(source)
    error = exc_info.value
    assert error.reason == "conversion-operator-ambiguous"
    assert len(error.candidate_signatures) == 2
    assert all(record["viable"] for record in error.candidate_mismatches)


@pytest.mark.parametrize("space", ["thread", "device", "constant", "threadgroup"])
def test_preprocessor_vector_conversion_retains_receiver_address_space(space):
    source = f"""
    struct Components {{
        float base;
        operator float2() const {space} {{ return float2(base + 1, base + 7); }}
    }};
    float2 convert(const {space} Components& item) {{ return static_cast<float2>(item); }}
    """
    output = MetalPreprocessor().preprocess(source)
    assert "return Components__operator_float2(item);" in output
    assert f"{space} const Components& self" in output


def test_preprocessor_lowers_materialized_template_functor():
    # After the struct-template materializer produces a concrete `Sum_float`, the
    # member-function lowering pass lowers its `operator()` and rewrites the call.
    code = """
    template <typename U>
    struct Sum { static constexpr constant U init = U(0); U operator()(U a, U b){ return a + b; } };

    [[kernel]] void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Sum<float> op;
        float acc = op(in[i], out[i]);
        out[i] = acc;
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "struct Sum_float {" in output
    assert (
        "float Sum_float__operator_call(thread Sum_float& self [[maybe_unused]], float a, float b)"
        in output
    )
    assert "Sum_float__operator_call(op, in[i], out[i])" in output
    # The primary template is left untouched (template methods are out of scope).
    assert "template <typename U>" in output
    # No dangling functor call survives on the concrete instance.
    assert "= op(" not in output


def test_preprocessor_substitutes_materialized_static_bool_and_int_constants():
    code = """
    template <int N>
    struct Reduction {
        static constant bool needs_reduction = N > 1;
        static constexpr int lane_count = N * 2;
        static constant int adjusted_count = base_count + 1;

        int apply(int value) const {
            return needs_reduction ? value + lane_count + adjusted_count : value;
        }
    };

    constant int base_count = 4;

    [[kernel]] void k(device int* out [[buffer(0)]]) {
        Reduction<1> reduction;
        out[0] = reduction.apply(out[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "int Reduction_1__apply(thread const Reduction_1& self [[maybe_unused]], int value)"
        in output
    )
    assert "return (false) ? value + (2) + (base_count + 1) : value;" in output
    assert "Reduction_1__apply(reduction, out[0])" in output


def test_preprocessor_resolves_transitive_static_initializer_dependencies():
    code = """
    template <int N>
    struct BlockShape {
        static constant int threadsM = N * 8;
        static constant int blockM = threadsM * 4;

        int block_size() const {
            return blockM;
        }
    };

    [[kernel]] void k(device int* out [[buffer(0)]]) {
        BlockShape<1> shape;
        out[0] = shape.block_size();
    }
    """

    output = MetalPreprocessor().preprocess(code)
    lowered = output.split("int BlockShape_1__block_size", 1)[1].split("}", 1)[0]

    assert "return (32);" in lowered
    assert "threadsM" not in lowered
    assert "blockM" not in lowered


def test_preprocessor_static_initializer_substitution_respects_shadowing_and_context():
    code = """
    struct Other { int value; };

    struct Constants {
        static constant int value = 2 + 3;
        int instance_value = 11;

        int parameter_shadow(int value) const {
            return value + instance_value;
        }

        int local_shadow() const {
            int value = 9;
            return value + instance_value;
        }

        int read(Other other) const {
            // keep value in comment
            const char* label = "value";
            return value + other.value + instance_value;
        }
    };
    """

    output = MetalPreprocessor()._lower_struct_member_functions(code)

    assert "return value + self.instance_value;" in output
    assert "int value = 9;\n            return value + self.instance_value;" in output
    assert "// keep value in comment" in output
    assert 'const char* label = "value";' in output
    assert "return (5) + other.value + self.instance_value;" in output
    assert "(11)" not in output


def test_preprocessor_elides_used_static_constants_from_lowered_functors():
    code = """
    struct Pair {
        float x;
        int y;
    };

    struct Shadow {
        float init;
    };

    struct ReduceOp {
        static constexpr constant float init = float(0);
        static constexpr constant bool enabled = true;
        static constexpr constant int lane_count = 4;
        static constexpr constant bfloat16_t bfloat_init = bfloat16_t(0);
        static constexpr constant Pair pair_init = Pair{1.0f, 2};
        static constexpr constant int first = second;
        static constexpr constant int second = first;
        static constant float runtime_value = 3.0f;

        float operator()(float value) const {
            return enabled ? value + init : value;
        }
    };

    void use_constants() {
        ReduceOp op;
        ReduceOp* ptr = &op;
        float before = op.init;
        float indirect = ptr->init;
        bool flag = op.enabled;
        int lanes = ReduceOp::lane_count;
        bfloat16_t bf = op.bfloat_init;
        Pair pair = op.pair_init;
        // op.init and ReduceOp::lane_count stay literal here.
        const char* label = "op.init ReduceOp::lane_count";
        {
            Shadow op;
            float shadowed = op.init;
        }
        float after = op.init;
        float runtime = op.runtime_value;
        int unresolved = op.first;
        float applied = op(before);
    }
    """

    output = MetalPreprocessor()._lower_struct_member_functions(code)

    assert "static constexpr constant float init" not in output
    assert "static constexpr constant bool enabled" not in output
    assert "static constexpr constant int lane_count" not in output
    assert "static constexpr constant bfloat16_t bfloat_init" not in output
    assert "static constexpr constant Pair pair_init" not in output
    assert "float before = (float(0));" in output
    assert "float indirect = (float(0));" in output
    assert "bool flag = true;" in output
    assert "int lanes = 4;" in output
    assert "bfloat16_t bf = (bfloat16_t(0));" in output
    assert "Pair pair = (Pair{1.0f,2});" in output
    assert "float shadowed = op.init;" in output
    assert "float after = (float(0));" in output
    assert "// op.init and ReduceOp::lane_count stay literal here." in output
    assert 'const char* label = "op.init ReduceOp::lane_count";' in output
    assert "static constant float runtime_value = 3.0f;" in output
    assert "float runtime = op.runtime_value;" in output
    assert "static constexpr constant int first = second;" in output
    assert "static constexpr constant int second = first;" in output
    assert "int unresolved = op.first;" in output
    assert "ReduceOp__operator_call(op, before)" in output


def test_preprocessor_preserves_storage_sensitive_static_constant_uses():
    code = """
    struct ReduceOp {
        static constexpr constant int value = 7;

        int operator()() const {
            return *(&ReduceOp::value);
        }
    };

    void observe() {
        ReduceOp op;
        constant int* qualified = &(ReduceOp::value);
        constant int* receiver = &op.value;
        constant int& alias = (ReduceOp::value);
        constant int& direct(ReduceOp::value);
        constant int& grouped((ReduceOp::value));
        constant int& direct_list{ReduceOp::value};
        constant int& copy_list = {ReduceOp::value};
        int bytes = sizeof(ReduceOp::value);
        int masked = 3 & op.value;
        bool enabled = true && op.value;
        int copied = op.value;
    }
    """

    output = MetalPreprocessor()._lower_struct_member_functions(code)

    storage = "_crosstl_metal_static_ReduceOp_value"
    assert "static constexpr constant int value = 7;" not in output
    assert f"constant int {storage} = 7;" in output
    assert f"return *(&{storage});" in output
    assert f"constant int* qualified = &({storage});" in output
    assert f"constant int* receiver = &{storage};" in output
    assert f"constant int& alias = ({storage});" in output
    assert f"constant int& direct({storage});" in output
    assert f"constant int& grouped(({storage}));" in output
    assert f"constant int& direct_list{{{storage}}};" in output
    assert f"constant int& copy_list = {{{storage}}};" in output
    assert f"int bytes = sizeof({storage});" in output
    assert "int masked = 3 & 7;" in output
    assert "bool enabled = true && 7;" in output
    assert "int copied = 7;" in output
    assert "*(&7)" not in output
    assert "&(7)" not in output


def test_preprocessor_materialized_template_struct_constructor_is_left_in_place():
    # Regression: a materialized template struct (`ReadWriter<T, U>` ->
    # `ReadWriter_float_float`) keeps a CONSTRUCTOR that still carries the
    # ORIGINAL template name `ReadWriter`, because only the struct header is
    # renamed. The `method_name == struct_name` constructor check therefore
    # cannot see it, and its sole "return type" is the qualifier macro
    # `METAL_FUNC`. Such a constructor must be LEFT IN PLACE like every other
    # constructor rather than lowered to a malformed
    # `METAL_FUNC ReadWriter_float_float__ReadWriter(...)` free function, which
    # previously made the materialized source fail to parse with
    # "Unexpected token in expression: CONST".
    code = """
    template <typename T, typename U>
    struct ReadWriter {
        const device T* in;
        int n;

        METAL_FUNC ReadWriter(const device T* in_, const int n_) : in(in_), n(n_) {}

        METAL_FUNC U read() const { return in[n]; }
    };

    [[kernel]] void k(
        const device float* src [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        ReadWriter<float, float> rw(src, 3);
        out[i] = rw.read();
    }
    """
    output = MetalPreprocessor().preprocess(code)
    # The template struct is materialized to a concrete struct.
    assert "struct ReadWriter_float_float {" in output
    # The struct carries a device pointer member, so it takes the pointer-member
    # promotion path: `in` leaves the struct and is threaded through `read` as a
    # promoted pointer parameter, while the scalar `self` still carries `n`.
    assert (
        "ReadWriter_float_float__read(thread const ReadWriter_float_float& self, "
        "const device float* crosstl_ptr_in)" in output
    )
    # The constructor is NOT lowered to a macro-typed free function; it is left
    # in place (rewritten to drop the promoted pointer parameter `in_`).
    assert "ReadWriter_float_float__ReadWriter(" not in output
    assert "METAL_FUNC ReadWriter_float_float__ReadWriter" not in output
    # The construction drops the pointer argument and the call forwards it.
    assert "ReadWriter_float_float rw(3)" in output
    assert "ReadWriter_float_float__read(rw, src)" in output
    # The materialized source parses cleanly (the original bug crashed here).
    ast = MetalParser(MetalLexer(output).tokenize()).parse()
    assert ast is not None


_POINTER_MEMBER_STRUCT = """
using namespace metal;

struct Rw {
  threadgroup float* buf;
  const device float* in;
  device float* out;
  int n;
  int total;

  Rw(threadgroup float* buf_,
     const device float* in_,
     device float* out_,
     const int n_)
      : buf(buf_), in(in_), out(out_), n(n_) {
    total = n_ * 2;
  }

  float load(int i) const {
    return buf[i] + in[i] + float(n) + float(total);
  }

  void store(int i) const {
    out[i] = buf[i];
  }
};

[[kernel]] void k(
    const device float* input [[buffer(0)]],
    device float* output [[buffer(1)]]) {
  threadgroup float shared[64];
  Rw rw = Rw(&shared[0], input, output, 8);
  float x = rw.load(2);
  rw.store(3);
  output[0] = x;
}
"""


def test_pointer_member_promotion_removes_pointer_members_from_struct():
    # A struct carrying device/threadgroup pointer members cannot be passed by
    # value under SPIR-V logical addressing, so its pointer members are promoted
    # OUT of the struct: the residual struct is a pure scalar aggregate and the
    # constructor drops the pointer parameters (and their initializer entries)
    # while still computing the scalar members.
    output = MetalPreprocessor().preprocess(_POINTER_MEMBER_STRUCT)
    struct_body = output.split("struct Rw {", 1)[1].split("};", 1)[0]
    # Scalar members remain; pointer members are gone.
    assert "int n;" in struct_body
    assert "int total;" in struct_body
    assert "float* buf;" not in struct_body
    assert "float* in;" not in struct_body
    assert "float* out;" not in struct_body
    # The constructor keeps only the scalar parameter and its computation.
    assert "Rw(const int n_) : n(n_)" in struct_body
    assert "total = n_ * 2;" in struct_body


def test_pointer_member_promotion_preserves_nested_aligned_byte_view():
    code = """
    struct Loader {
      threadgroup float* dst;
      const device float* src;
      int offset;

      struct alignas(sizeof(float)) ReadVector {
        uchar v[sizeof(float) * 2];
      };

      Loader(
          threadgroup float* dst_,
          const device float* src_,
          int offset_)
          : dst(dst_ + offset_), src(src_ + offset_), offset(offset_) {}

      void copy() const {
        *((threadgroup ReadVector*)(&dst[0])) =
            *((const device ReadVector*)(&src[0]));
      }
    };

    kernel void k(const device float* input [[buffer(0)]]) {
      threadgroup float shared[4];
      Loader loader(&shared[0], input, 1);
      loader.copy();
    }
    """

    output = MetalPreprocessor(promote_derived_pointer_members=True).preprocess(code)

    assert "struct alignas(sizeof(float)) ReadVector" in output
    assert "uchar v[sizeof(float) * 2];" in output
    assert "threadgroup ReadVector*" in output
    assert "const device ReadVector*" in output
    ast = MetalParser(MetalLexer(output, preprocess=False).tokenize()).parse()
    loader = next(struct for struct in ast.structs if struct.name == "Loader")
    assert [nested.name for nested in loader.nested_structs] == ["ReadVector"]
    assert len(loader.nested_structs[0].alignas) == 1
    assert loader.nested_structs[0].alignas[0].name == "sizeof"


def test_pointer_member_promotion_threads_pointers_through_methods():
    # Each instance method is lowered to a free function that takes `self`
    # followed by the promoted pointer parameters; the body references pointer
    # members through the (uniquely prefixed) parameters and scalar members
    # through `self`.
    output = MetalPreprocessor().preprocess(_POINTER_MEMBER_STRUCT)
    assert (
        "float Rw__load(thread const Rw& self, threadgroup float* crosstl_ptr_buf, "
        "const device float* crosstl_ptr_in, device float* crosstl_ptr_out, "
        "int i)" in output
    )
    assert (
        "return crosstl_ptr_buf[i] + crosstl_ptr_in[i] + float(self.n) "
        "+ float(self.total);" in output
    )
    assert (
        "void Rw__store(thread const Rw& self, threadgroup float* crosstl_ptr_buf, "
        "const device float* crosstl_ptr_in, device float* crosstl_ptr_out, "
        "int i)" in output
    )
    assert "crosstl_ptr_out[i] = crosstl_ptr_buf[i];" in output


def test_pointer_member_promotion_resolves_owner_alias_casts():
    code = """
    struct Writer {
      using elem_type = float;
      device elem_type* output;

      Writer(device elem_type* output_) : output(output_) {}

      device elem_type* data() const {
        return (device elem_type*)output;
      }
    };

    [[kernel]] void k(device float* result [[buffer(0)]]) {
      Writer writer(result);
      writer.data()[0] = 1.0f;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "device float* Writer__data(thread const Writer& self, "
        "device float* crosstl_ptr_output)" in output
    )
    assert "return (device float*)crosstl_ptr_output;" in output
    assert "Writer__data(writer, result)" in output


def test_pointer_member_promotion_rewrites_construction_and_calls():
    # The construction drops the pointer arguments (the scalar `8` remains) and
    # each method call forwards the construction's pointer expressions in
    # declaration order.
    output = MetalPreprocessor().preprocess(_POINTER_MEMBER_STRUCT)
    assert "Rw rw = Rw(8);" in output
    assert "Rw__load(rw, &shared[0], input, output, 2)" in output
    assert "Rw__store(rw, &shared[0], input, output, 3)" in output
    # The lowered source parses cleanly.
    ast = MetalParser(MetalLexer(output).tokenize()).parse()
    assert ast is not None


def test_pointer_member_promotion_rewrites_internal_method_calls():
    code = """
    struct Writer {
      device float* output;
      int offset;

      Writer(device float* output_, int offset_)
          : output(output_), offset(offset_) {}

      void store(int index, float value) {
        output[offset + index] = value;
      }

      void store_pair(int index, float value) {
        store(index, value);
        this->store(index + 1, value);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      Writer writer(output, 2);
      writer.store_pair(0, 1.0f);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    forwarded_call = "Writer__store(self, crosstl_ptr_output, index, value);"
    assert output.count(forwarded_call) == 1
    assert "Writer__store(self, crosstl_ptr_output, index + 1, value);" in output
    assert "Writer__store_pair(writer, output, 0, 1.0f);" in output
    assert MetalParser(MetalLexer(output).tokenize()).parse() is not None


def test_pointer_member_promotion_forwards_through_chained_helper_parameters():
    code = """
    struct Loader {
      threadgroup float* dst;
      const device float* src;
      int offset;

      Loader(
          threadgroup float* dst_,
          const device float* src_,
          int offset_)
          : dst(dst_), src(src_), offset(offset_) {}

      void copy() const {
        dst[offset] = src[offset];
      }
    };

    void consume(Loader loader) {
      loader.copy();
    }

    void relay(Loader loader) {
      consume(loader);
    }

    void relay(int value) {}

    kernel void k(
        const device float* input [[buffer(0)]],
        device float* output [[buffer(1)]]) {
      threadgroup float shared[8];
      Loader loader(&shared[0], input, 2);
      relay(loader);
      relay(7);
      output[0] = shared[2];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    consume_signature = (
        "void consume(Loader loader, "
        "threadgroup float* crosstl_ptr_loader_dst, "
        "const device float* crosstl_ptr_loader_src)"
    )
    relay_signature = (
        "void relay(Loader loader, "
        "threadgroup float* crosstl_ptr_loader_dst, "
        "const device float* crosstl_ptr_loader_src)"
    )
    assert consume_signature in output
    assert relay_signature in output
    assert (
        "Loader__copy(loader, crosstl_ptr_loader_dst, "
        "crosstl_ptr_loader_src);" in output
    )
    assert (
        "consume(loader, crosstl_ptr_loader_dst, " "crosstl_ptr_loader_src);" in output
    )
    assert "relay(loader, &shared[0], input);" in output
    assert "void relay(int value)" in output
    assert "relay(7);" in output
    assert "crosstl_ptr_dst[self.offset] = crosstl_ptr_src[self.offset];" in output
    assert MetalParser(MetalLexer(output).tokenize()).parse() is not None


def test_pointer_member_promotion_helper_forwarding_fails_closed_without_roots():
    code = """
    struct Loader {
      threadgroup float* dst;
      const device float* src;

      Loader(threadgroup float* dst_, const device float* src_)
          : dst(dst_), src(src_) {}

      void copy() const {
        dst[0] = src[0];
      }
    };

    void consume(Loader loader) {
      loader.copy();
    }

    kernel void k(
        const device float* input [[buffer(0)]],
        device float* output [[buffer(1)]],
        bool select [[buffer(2)]]) {
      threadgroup float left_storage[1];
      threadgroup float right_storage[1];
      Loader left(&left_storage[0], input);
      Loader right(&right_storage[0], input);
      consume(select ? left : right);
      output[0] = left_storage[0] + right_storage[0];
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    assert excinfo.value.reason == "promoted-pointer-forwarding-unresolved"
    assert excinfo.value.struct_name == "Loader"
    assert excinfo.value.method_name == "consume"
    assert excinfo.value.requested_signature == "consume(select ? left : right)"


def test_pointer_member_promotion_via_using_alias():
    # A struct constructed through a local `using` alias
    # (`using T = Struct; T v = T(...)`) is still promoted, and the alias
    # construction drops the pointer arguments.
    code = """
    using namespace metal;

    struct Rw {
      threadgroup float* buf;
      const device float* in;
      int n;
      Rw(threadgroup float* buf_, const device float* in_, const int n_)
          : buf(buf_), in(in_), n(n_) {}
      float load(int i) const { return buf[i] + in[i] + float(n); }
    };

    [[kernel]] void k(
        const device float* input [[buffer(0)]],
        device float* output [[buffer(1)]],
        uint tid [[thread_position_in_grid]]) {
      threadgroup float shared[64];
      using rw_t = Rw;
      rw_t rw = rw_t(&shared[0], input, 8);
      output[tid] = rw.load(int(tid));
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "buf;" not in output.split("struct Rw {", 1)[1].split("};", 1)[0]
    assert "rw_t rw = rw_t(8);" in output
    assert "Rw__load(rw, &shared[0], input, int(tid))" in output


def test_pointer_member_promotion_bails_when_pointer_not_from_ctor_parameter():
    # If a pointer member is NOT sourced directly from a constructor parameter,
    # the construction cannot supply its expression, so the struct is left on the
    # ordinary lowering path (its pointer member stays in the struct).
    code = """
    using namespace metal;

    struct Holder {
      device float* out;
      int n;
      Holder(const int n_) : n(n_) { out = nullptr; }
      float read(int i) const { return out[i] + float(n); }
    };

    [[kernel]] void k(device float* dst [[buffer(0)]]) {
      Holder h = Holder(4);
      dst[0] = h.read(1);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    # `out` stays a member (not promoted) because it is not a constructor
    # parameter; the method keeps the ordinary reference-receiver signature and
    # accesses the pointer through `self.out`.
    assert "device float* out;" in output
    assert "Holder__read(thread const Holder& self, int i)" in output
    assert "self.out[i]" in output
    assert "crosstl_ptr_out" not in output


def test_pointer_member_promotion_leaves_pointerless_structs_unchanged():
    # A struct without pointer members is untouched by the promotion path: it is
    # lowered with no promoted parameters.
    code = """
    using namespace metal;

    struct Adder {
      int bias;
      Adder(const int bias_) : bias(bias_) {}
      int apply(int x) const { return x + bias; }
    };

    [[kernel]] void k(device int* out [[buffer(0)]]) {
      Adder a = Adder(5);
      out[0] = a.apply(3);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "int Adder__apply(thread const Adder& self, int x)" in output
    assert "Adder__apply(a, 3)" in output
    assert "crosstl_ptr" not in output


def test_pointer_member_promotion_resolves_receiver_per_construction():
    # Two kernels reuse the receiver name `rw` for different pointer expressions;
    # each call forwards the pointer expression from its NEAREST preceding
    # construction.
    code = """
    using namespace metal;

    struct Rw {
      const device float* in;
      int n;
      Rw(const device float* in_, const int n_) : in(in_), n(n_) {}
      float load(int i) const { return in[i] + float(n); }
    };

    [[kernel]] void k1(const device float* a [[buffer(0)]], device float* o [[buffer(1)]]) {
      Rw rw = Rw(a, 1);
      o[0] = rw.load(0);
    }

    [[kernel]] void k2(const device float* b [[buffer(0)]], device float* o [[buffer(1)]]) {
      Rw rw = Rw(b, 2);
      o[0] = rw.load(0);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "Rw__load(rw, a, 0)" in output
    assert "Rw__load(rw, b, 0)" in output


def test_preprocessor_lowering_qualifies_member_only_when_not_shadowed():
    # A member reference shadowed by a parameter or a local stays bare; the
    # `this->member` spelling is always rewritten to `self.member`.
    code = """
    struct C { float scale; float apply(float scale){ return this->scale * scale; } };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        C c;
        c.scale = 2.0;
        out[i] = c.apply(out[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    # `this->scale` -> `self.scale`; the parameter `scale` is NOT rewritten.
    assert "return self.scale * scale;" in output
    assert "C__apply(c, out[i])" in output


def test_preprocessor_member_qualification_respects_local_shadow_scope():
    code = """
    struct Reader {
      float elem;
      int n;

      float read(bool replace) const {
        float2 factors = {1.0f / n, -1.0f / n};
        float result = elem + factors.x;
        if (replace) {
          float elem = 2.0f;
          result += elem;
        }
        return result + elem;
      }
    };
    """

    output = MetalPreprocessor().preprocess(code)

    assert output.count("/ self.n") == 2
    assert "float result = self.elem + factors.x;" in output
    assert "float elem = 2.0f;" in output
    assert "result += elem;" in output
    assert "return result + self.elem;" in output


def test_preprocessor_promoted_member_qualification_respects_shadow_scope():
    code = """
    struct Reader {
      const device float* input;
      float elem;

      Reader(const device float* input_, float elem_)
          : input(input_), elem(elem_) {}

      float read(bool replace) const {
        float result = elem + input[0];
        if (replace) {
          float elem = 2.0f;
          result += elem;
        }
        return result + elem;
      }
    };

    kernel void run(
        const device float* input [[buffer(0)]],
        device float* output [[buffer(1)]]) {
      Reader reader(input, 1.0f);
      output[0] = reader.read(true);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float result = self.elem + crosstl_ptr_input[0];" in output
    assert "float elem = 2.0f;" in output
    assert "result += elem;" in output
    assert "return result + self.elem;" in output


def test_preprocessor_lowering_is_noop_without_struct_methods():
    # Regression-safety: a struct with no member functions (and the surrounding
    # kernel) must be byte-identical after the lowering pass.
    code = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct Plain { float x; float y; };\n"
        "kernel void k(device float* o [[buffer(0)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "    Plain p;\n"
        "    p.x = 1.0;\n"
        "    o[i] = p.x + p.y;\n"
        "}\n"
    )
    preprocessor = MetalPreprocessor()
    assert preprocessor._lower_struct_member_functions(code) == code


def test_preprocessor_lowering_leaves_method_free_source_untouched():
    # Regression-safety: a kernel with no structs at all is byte-identical.
    code = (
        "kernel void k(device float* o [[buffer(0)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "    o[i] = o[i] * 2.0;\n"
        "}\n"
    )
    preprocessor = MetalPreprocessor()
    assert preprocessor._lower_struct_member_functions(code) == code


def test_preprocessor_instantiates_template_method_from_buffer_element_arg():
    # A CALLED template member method is instantiated from a buffer-element
    # argument (`in[i]` whose element type is float) and lowered to a concrete
    # free function `S__m__float(thread S& self, float val)`; the call is rewritten.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val + val; } };

    kernel void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        out[i] = op.reduce(in[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        in output
    )
    assert "Sum__reduce__float(op, in[i])" in output
    # The struct is data-only; the template method is gone from it.
    assert "template" not in output.split("struct Sum")[1].split("}")[0]
    # No dangling template-method call survives.
    assert "op.reduce(" not in output


def test_preprocessor_instantiates_template_method_from_pointer_arguments():
    code = """
    struct Tile {
      template <typename U>
      void store(device U* dst, int ld) { dst[0] = dst[ld]; }
      template <typename U>
      void load(const device U* src, int ld) { U value = src[ld]; }
    };

    kernel void k(
        device half* input [[buffer(0)]],
        device float* output [[buffer(1)]],
        const constant int& offset [[buffer(2)]]) {
        Tile tile;
        tile.store(output, 1);
        tile.load(input + offset, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__store__float(tile, output, 1)" in output
    assert "Tile__load__half(tile, input + offset, 1)" in output
    assert "tile.store(" not in output
    assert "tile.load(" not in output


def test_preprocessor_infers_addressed_buffer_element_pointer_for_nested_call():
    code = """
    struct Fragment {
      template <typename SrcPtrType>
      static float load(SrcPtrType src) { return float(src[0]); }
    };

    struct Tile {
      template <typename U>
      float load(const device U* src, int i, int j) {
        return Fragment::load(&(src[(i * 8) * 36 + (j * 8)]));
      }
    };

    kernel void k(
        const device half* input [[buffer(0)]],
        device float* output [[buffer(1)]],
        uint index [[thread_position_in_grid]]) {
      Tile tile;
      output[index] = tile.load(input, int(index), 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "float Fragment__load__const_device_half_ptr(const device half* src)" in output
    )
    assert (
        "Fragment__load__const_device_half_ptr("
        "&(src[(i * 8) * 36 + (j * 8)]))" in output
    )
    assert "Tile__load__half(tile, input, int(index), 1)" in output
    assert "Fragment::load(" not in output


def test_preprocessor_preserves_const_threadgroup_pointer_in_nested_call():
    code = """
    struct Fragment {
      template <typename SrcPtrType>
      static float load(SrcPtrType src) { return float(src[0]); }
    };

    struct Tile {
      template <typename U>
      float load(const threadgroup U* src, int index) {
        return Fragment::load(&(src[index]));
      }
    };

    kernel void k(
        device float* output [[buffer(0)]],
        uint index [[thread_position_in_grid]]) {
      threadgroup half shared_values[64];
      Tile tile;
      output[index] = tile.load(shared_values, int(index));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "float Fragment__load__const_threadgroup_half_ptr("
        "const threadgroup half* src)" in output
    )
    assert "Fragment__load__const_threadgroup_half_ptr(&(src[index]))" in output
    assert "Tile__load__half(tile, shared_values, int(index))" in output


def test_preprocessor_preserves_generic_pointer_argument_expressions():
    code = """
    struct Loader {
      template <typename Pointer>
      float load(Pointer src) { return float(src[0]); }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint offset [[thread_position_in_grid]]) {
      Loader loader;
      out[0] = loader.load(src);
      out[1] = loader.load(src + offset);
      out[2] = loader.load(offset + src);
      out[3] = loader.load(src - offset);
      out[4] = loader.load(&(src[offset]));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    helper = (
        "float Loader__load__const_device_half_ptr("
        "thread Loader& self [[maybe_unused]], const device half* src)"
    )
    assert output.count(helper) == 1
    assert "Loader__load__const_device_half_ptr(loader, src)" in output
    assert "Loader__load__const_device_half_ptr(loader, src + offset)" in output
    assert "Loader__load__const_device_half_ptr(loader, offset + src)" in output
    assert "Loader__load__const_device_half_ptr(loader, src - offset)" in output
    assert "Loader__load__const_device_half_ptr(loader, &(src[offset]))" in output
    assert "Loader__load__half(" not in output


def test_preprocessor_preserves_addressed_pointer_through_auto_locals():
    code = """
    struct Loader {
      template <typename Pointer>
      float load(Pointer src) { return float(src[0]); }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint offset [[thread_position_in_grid]]) {
      Loader loader;
      auto cast_ptr = static_cast<const device half*>(src);
      auto offset_ptr = cast_ptr + offset;
      auto copied_ptr = offset_ptr;
      out[0] = loader.load(cast_ptr);
      out[1] = loader.load(offset_ptr);
      out[2] = loader.load(copied_ptr);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    helper = (
        "float Loader__load__const_device_half_ptr("
        "thread Loader& self [[maybe_unused]], const device half* src)"
    )
    assert output.count(helper) == 1
    assert "Loader__load__const_device_half_ptr(loader, cast_ptr)" in output
    assert "Loader__load__const_device_half_ptr(loader, offset_ptr)" in output
    assert "Loader__load__const_device_half_ptr(loader, copied_ptr)" in output
    assert "Loader__load__half(" not in output


def test_preprocessor_declared_pointer_parameter_still_binds_pointee():
    code = """
    struct Loader {
      template <typename U>
      float load(const device U* src) { return float(src[0]); }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint offset [[thread_position_in_grid]]) {
      Loader loader;
      out[0] = loader.load(src);
      out[1] = loader.load(src + offset);
      out[2] = loader.load(offset + src);
      out[3] = loader.load(src - offset);
      out[4] = loader.load(&(src[offset]));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    helper = "float Loader__load__half(thread Loader& self [[maybe_unused]], const device half* src)"
    assert output.count(helper) == 1
    assert "Loader__load__half(loader, src)" in output
    assert "Loader__load__half(loader, src + offset)" in output
    assert "Loader__load__half(loader, offset + src)" in output
    assert "Loader__load__half(loader, src - offset)" in output
    assert "Loader__load__half(loader, &(src[offset]))" in output
    assert "Loader__load__const_device_half_ptr(" not in output


def test_preprocessor_matches_concrete_pointer_template_member_parameters():
    code = """
    struct Loader {
      template <typename Tag>
      float load_pointer(const device float* src, Tag tag) {
        return src[0] + tag;
      }

      template <typename Tag>
      float load_qualified(const volatile device float* src, Tag tag) {
        return src[0] + tag;
      }
    };

    kernel void k(
        const device float* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load_pointer(src, 1);
      out[1] = loader.load_qualified(src, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "float Loader__load_pointer__int(thread Loader& self [[maybe_unused]], "
        "const device float* src, int tag)" in output
    )
    assert (
        "float Loader__load_qualified__int(thread Loader& self [[maybe_unused]], "
        "const volatile device float* src, int tag)" in output
    )


@pytest.mark.parametrize(
    ("alias_declarations", "declared_pointee", "argument_pointee"),
    [
        pytest.param(
            "typedef half float16_t;",
            "half",
            "float16_t",
            id="typedef-argument",
        ),
        pytest.param(
            "using scalar_t = half;\nusing source_t = scalar_t;",
            "half",
            "source_t",
            id="using-argument-chain",
        ),
        pytest.param(
            "typedef half scalar_t;\ntypedef scalar_t source_t;",
            "source_t",
            "half",
            id="typedef-declaration-chain",
        ),
    ],
)
def test_preprocessor_matches_global_pointer_pointee_aliases(
    alias_declarations, declared_pointee, argument_pointee
):
    code = f"""
    {alias_declarations}

    struct Loader {{
      template <typename Tag>
      float load(const device {declared_pointee}* src, Tag tag) {{
        return float(src[0]) + tag;
      }}
    }};

    kernel void k(
        const device {argument_pointee}* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {{
      Loader loader;
      out[0] = loader.load(src, 1);
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load__int(loader, src, 1)" in output
    assert "loader.load(" not in output


def test_preprocessor_matches_local_pointer_pointee_alias_chain():
    code = """
    struct Loader {
      template <typename Tag>
      float load(const device half* src, Tag tag) {
        return float(src[0]) + tag;
      }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      typedef half scalar_t;
      using source_t = scalar_t;
      const device source_t* local_src = src;
      Loader loader;
      out[0] = loader.load(local_src, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load__int(loader, local_src, 1)" in output


def test_preprocessor_resolves_shadowed_pointer_pointee_alias_at_each_call():
    code = """
    using element_t = int;

    struct Loader {
      template <typename Tag>
      int load_half(const device half* src, Tag tag) {
        return int(src[0]) + tag;
      }

      template <typename Tag>
      int load_int(const device int* src, Tag tag) {
        return src[0] + tag;
      }
    };

    kernel void k(
        const device half* half_src [[buffer(0)]],
        const device int* int_src [[buffer(1)]],
        device int* out [[buffer(2)]]) {
      Loader loader;
      {
        using element_t = half;
        const device element_t* inner_src = half_src;
        out[0] = loader.load_half(inner_src, 1);
      }
      const device element_t* outer_src = int_src;
      out[1] = loader.load_int(outer_src, 2);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load_half__int(loader, inner_src, 1)" in output
    assert "Loader__load_int__int(loader, outer_src, 2)" in output


@pytest.mark.parametrize(
    ("alias_declarations", "argument_pointee"),
    [
        pytest.param("using source_t = int;", "source_t", id="incompatible"),
        pytest.param(
            "using source_t = later_t;\nusing later_t = half;",
            "source_t",
            id="unresolved-forward",
        ),
        pytest.param(
            "using first_t = second_t;\nusing second_t = first_t;",
            "first_t",
            id="cycle",
        ),
    ],
)
def test_preprocessor_rejects_unproved_pointer_pointee_alias_equivalence(
    alias_declarations, argument_pointee
):
    code = f"""
    {alias_declarations}

    struct Loader {{
      template <typename Tag>
      float load(const device half* src, Tag tag) {{ return float(tag); }}
    }};

    kernel void k(
        const device {argument_pointee}* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {{
      Loader loader;
      out[0] = loader.load(src, 1);
    }}
    """

    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_allows_pointer_qualification_added_through_pointee_alias():
    code = """
    using readonly_half_t = const half;

    struct Loader {
      template <typename Tag>
      float load(device readonly_half_t* src, Tag tag) {
        return float(src[0]) + tag;
      }
    };

    kernel void k(
        device half* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load(src, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load__int(loader, src, 1)" in output


def test_preprocessor_rejects_pointer_qualification_dropped_through_pointee_alias():
    code = """
    using readonly_half_t = const half;

    struct Loader {
      template <typename Tag>
      float load(device half* src, Tag tag) { return float(tag); }
    };

    kernel void k(
        device readonly_half_t* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load(src, 1);
    }
    """

    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(code)


@pytest.mark.parametrize(
    ("declared_type", "actual_parameter"),
    [
        pytest.param(
            "const device float*",
            "const device int* value [[buffer(0)]],",
            id="pointer-pointee",
        ),
        pytest.param(
            "const device float*",
            "const volatile device float* value [[buffer(0)]],",
            id="dropped-volatile",
        ),
    ],
)
def test_preprocessor_rejects_concrete_pointer_template_member_parameter_mismatch(
    declared_type, actual_parameter
):
    code = f"""
    struct Loader {{
      template <typename Tag>
      float load({declared_type} value, Tag tag) {{ return float(tag); }}
    }};

    kernel void k(
        {actual_parameter}
        device float* out [[buffer(1)]]) {{
      Loader loader;
      out[0] = loader.load(value, 1);
    }}
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.requested_signature == "loader.load(value, 1)"
    assert "did not bind consistently" in str(error)


def test_preprocessor_rejects_concrete_array_pointee_mismatch():
    code = """
    struct Loader {
      template <typename Tag>
      float load(thread float values[4], Tag tag) { return float(tag); }
    };

    kernel void k(device float* out [[buffer(0)]]) {
      thread int values[4];
      Loader loader;
      out[0] = loader.load(values, 1);
    }
    """

    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_validates_dependent_concrete_pointer_pointee_portion():
    source = """
    template <typename Left, typename Right>
    struct Pair { Left first; Right second; };

    struct Loader {
      template <typename Tag>
      float load(const device Pair<Tag, float>* value, Tag tag) {
        return float(tag);
      }
    };

    kernel void k(
        const device Pair<int, RIGHT_TYPE>* value [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load(value, 1);
    }
    """

    output = MetalPreprocessor().preprocess(source.replace("RIGHT_TYPE", "float"))
    assert "Loader__load__int(loader, value, 1)" in output

    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(source.replace("RIGHT_TYPE", "int"))


def test_preprocessor_selects_template_pointer_overload_by_concrete_pointee():
    code = """
    struct Loader {
      template <typename Tag>
      int load_pointer(const device float* src, Tag tag) {
        return int(src[0]) + tag;
      }

      template <typename Tag>
      int load_pointer(const device int* src, Tag tag) {
        return src[0] + tag;
      }
    };

    kernel void k(
        const device int* src [[buffer(0)]],
        device int* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load_pointer(src, 1);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "int Loader__load_pointer__int(thread Loader& self [[maybe_unused]], "
        "const device int* src, int tag)" in output
    )
    assert "const device float* src, int tag" not in output


def test_preprocessor_preserves_scalar_conversion_for_concrete_parameter():
    code = """
    struct Loader {
      template <typename Tag>
      float load(float value, Tag tag) { return value + tag; }
    };

    kernel void k(device float* out [[buffer(0)]]) {
      Loader loader;
      out[0] = loader.load(1, 2);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load__int(loader, 1, 2)" in output
    assert (
        "float Loader__load__int(thread Loader& self [[maybe_unused]], float value, int tag)"
        in output
    )


def test_preprocessor_instantiates_explicit_value_template_member_call():
    code = """
    struct Reducer {
      template <int N>
      int reduce_many(int best, thread int* values, uint offset) {
        for (int i = 0; i < N; i++) {
          best += values[i] + int(offset);
        }
        return best;
      }
    };

    kernel void k(
        device int* output [[buffer(0)]],
        uint index [[thread_position_in_grid]]) {
      Reducer reducer;
      int values[4] = {1, 2, 3, 4};
      output[index] = reducer.template reduce_many<4>(0, values, index);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "int Reducer__reduce_many__4(" in output
    assert "for (int i = 0; i < 4; i++)" in output
    assert "Reducer__reduce_many__4(reducer, 0, values, index)" in output
    assert "reducer.template reduce_many" not in output
    assert "reducer.reduce_many" not in output


def test_preprocessor_binds_float16_threadgroup_array_to_explicit_member_template():
    code = """
    typedef half float16_t;

    struct Tile {
      template <typename U, int StrideX, int StrideY>
      void load(const threadgroup U* src) {
        U value = src[StrideX + StrideY];
      }
    };

    kernel void float_path(device float* output [[buffer(0)]]) {
      threadgroup float Ws[16];
      Tile tile;
      tile.template load<float, 4, 1>(Ws);
      output[0] = Ws[0];
    }

    kernel void float16_path(device float16_t* output [[buffer(0)]]) {
      threadgroup float16_t Ws[16];
      Tile tile;
      tile.template load<float16_t, 4, 1>(Ws + 1);
      output[0] = Ws[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_4_1(tile, Ws)" in output
    assert "Tile__load__float16_t_4_1(tile, Ws + 1)" in output
    assert "const threadgroup float16_t* src" in output
    assert "tile.template load" not in output


def test_preprocessor_instantiates_template_method_on_nested_struct_field():
    code = """
    struct Tile {
      template <typename T, int Rows, int Cols, int Leading, int Threads>
      void load(threadgroup T* src) {
        src[Rows + Cols + Leading + Threads] = T(1);
      }
    };

    struct BlockMMA {
      Tile Atile;

      void mma(threadgroup float* As) {
        Atile.template load<float, 1, 1, (36), (1)>(As);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      threadgroup float As[64];
      BlockMMA block;
      block.mma(As);
      output[0] = As[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_1_1_36_1(self.Atile, As)" in output
    assert "void Tile__load__float_1_1_36_1(" in output
    assert "self.Atile.template load" not in output
    assert "self.Atile.load" not in output


def test_preprocessor_instantiates_template_method_on_external_nested_field():
    code = """
    struct Tile {
      template <typename T, int Width>
      void load(threadgroup T* src) { src[Width] = T(1); }
    };

    struct Block { Tile tile; };

    kernel void k(device float* output [[buffer(0)]]) {
      threadgroup float values[8];
      Block block;
      block.tile.template load<float, 4>(values);
      output[0] = values[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_4(block.tile, values)" in output
    assert "void Tile__load__float_4(" in output
    assert "block.tile.template load" not in output


def test_preprocessor_instantiates_template_method_on_pointer_receiver():
    code = """
    struct Tile {
      template <typename T, int Width>
      void load(threadgroup T* src) { src[Width] = T(1); }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      threadgroup float values[8];
      Tile tile;
      thread Tile* tile_ptr = &tile;
      tile_ptr->template load<float, 4>(values);
      output[0] = values[4];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_4(tile_ptr[0], values)" in output
    assert "void Tile__load__float_4(" in output
    assert "tile_ptr->template load" not in output


def test_preprocessor_instantiates_template_method_on_nested_pointer_field():
    code = """
    struct Tile {
      template <typename T, int Width>
      void load(threadgroup T* src) { src[Width] = T(1); }
    };

    struct Holder { thread Tile* tile; };

    kernel void k(device float* output [[buffer(0)]]) {
      threadgroup float values[8];
      Tile tile;
      Holder holder{&tile};
      holder.tile->template load<float, 4>(values);
      output[0] = values[4];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_4(holder.tile[0], values)" in output
    assert "void Tile__load__float_4(" in output
    assert "holder.tile->template load" not in output


def test_preprocessor_instantiates_member_template_with_default_arguments():
    code = """
    struct Tile {
      template <typename T = float, int Width = 4>
      void load(threadgroup T* src) { src[Width] = T(1); }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      threadgroup float values[8];
      Tile tile;
      tile.template load<>(values);
      output[0] = values[4];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float_4(tile, values)" in output
    assert "void Tile__load__float_4(" in output
    assert "tile.template load" not in output


def test_preprocessor_resolves_local_constants_in_template_member_arguments():
    code = """
    template <typename T, T Value>
    struct integral_constant {
      static constexpr T value = Value;
    };

    template <int Value>
    using Int = integral_constant<int, Value>;

    struct Loader {
      template <typename Stride>
      int load(Stride stride) { return stride.value; }

      template <int Width>
      int explicit_width() { return Width; }
    };

    kernel void first(device int* output [[buffer(0)]]) {
      constexpr int Padding = 8;
      Loader loader;
      output[0] = loader.load(Int<Padding>{});
      output[1] = loader.template explicit_width<Padding>();
      {
        constexpr int Padding = 4;
        output[2] = loader.load(Int<Padding>{});
      }
      output[3] = loader.load(Int<Padding>{});
    }

    kernel void second(device int* output [[buffer(0)]]) {
      using Scalar = half;
      constexpr int Padding = 8 + 16 / sizeof(Scalar);
      Loader loader;
      output[0] = loader.load(Int<Padding>{});
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__load__Int_8(loader, Int<Padding>{})" in output
    assert "Loader__load__Int_4(loader, Int<Padding>{})" in output
    assert "Loader__load__Int_16(loader, Int<Padding>{})" in output
    assert "Loader__explicit_width__8(loader)" in output
    assert (
        "int Loader__load__Int_8(thread Loader& self [[maybe_unused]], Int<8> stride [[maybe_unused]])"
        in output
    )
    assert (
        "int Loader__load__Int_4(thread Loader& self [[maybe_unused]], Int<4> stride [[maybe_unused]])"
        in output
    )
    assert (
        "int Loader__load__Int_16(thread Loader& self [[maybe_unused]], Int<16> stride [[maybe_unused]])"
        in output
    )
    assert (
        "int Loader__explicit_width__8(thread Loader& self [[maybe_unused]])" in output
    )


def test_preprocessor_does_not_borrow_template_member_constant_from_sibling():
    code = """
    template <typename T, T Value>
    struct integral_constant { static constexpr T value = Value; };

    template <int Value>
    using Int = integral_constant<int, Value>;

    struct Loader {
      template <typename Stride>
      int load(Stride stride) { return stride.value; }
    };

    kernel void concrete(device int* output [[buffer(0)]]) {
      constexpr int Padding = 8;
      Loader loader;
      output[0] = loader.load(Int<Padding>{});
    }

    kernel void unresolved(
        device int* output [[buffer(0)]],
        constant int& runtime_padding [[buffer(1)]]) {
      const int Padding = runtime_padding;
      Loader loader;
      output[0] = loader.load(Int<Padding>{});
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert output.count("Loader__load__Int_8(loader, Int<Padding>{})") == 1
    assert "Loader__load__Int_Padding(loader, Int<Padding>{})" in output


def test_preprocessor_resolves_local_constant_in_instantiated_member_body():
    code = """
    template <typename T, T Value>
    struct integral_constant { static constexpr T value = Value; };

    template <int Value>
    using Int = integral_constant<int, Value>;

    struct Loader {
      template <typename Stride>
      int consume(Stride stride) { return stride.value; }

      template <typename T>
      int run(T value) {
        constexpr int Padding = 4;
        return value + consume(Int<Padding>{});
      }
    };

    kernel void k(device int* output [[buffer(0)]]) {
      Loader loader;
      output[0] = loader.run(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Loader__run__int(loader, output[0])" in output
    assert "Loader__consume__Int_4(self, Int<Padding>{})" in output
    assert (
        "int Loader__consume__Int_4(thread Loader& self [[maybe_unused]], Int<4> stride [[maybe_unused]])"
        in output
    )
    assert "Loader__consume__Int_Padding" not in output


def test_preprocessor_selects_template_member_overload_by_arity():
    code = """
    struct Tile {
      template <typename U, int StrideX, int StrideY>
      void load(const threadgroup U* src) { U value = src[0]; }

      template <typename U>
      void load(const device U* src, int stride) { U value = src[stride]; }
    };

    kernel void k(
        const device float* input [[buffer(0)]],
        const constant int& stride [[buffer(1)]]) {
        Tile tile;
        tile.load(input, stride);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__load__float(tile, input, stride)" in output
    assert (
        "void Tile__load__float(thread Tile& self [[maybe_unused]], "
        "const device float* src, int stride)" in output
    )
    assert "StrideX" not in output
    assert "StrideY" not in output
    assert "tile.load(" not in output


def test_preprocessor_selects_reference_template_overload_with_pointer_field():
    code = """
    struct Params { const int ldc; const int fdc; };
    struct Transform { float scale; };
    struct Tile {
      template <typename UnaryEpilogue>
      void apply(thread const UnaryEpilogue& op) {}

      template <typename BinaryEpilogue>
      void apply(
          const device half* src,
          const int ldc,
          const int fdc,
          thread const BinaryEpilogue& op) {}
    };

    kernel void k(
        const device half* input [[buffer(0)]],
        const constant Params* params [[buffer(1)]]) {
        Tile tile;
        Transform transform;
        tile.apply(input, params->ldc, params->fdc, transform);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "Tile__apply__Transform(tile, input, params->ldc, params->fdc, transform)"
        in output
    )
    assert (
        "void Tile__apply__Transform(thread Tile& self [[maybe_unused]], const device half* src, "
        "const int ldc, const int fdc, thread const Transform& op)" in output
    )
    assert "tile.apply(" not in output


def test_preprocessor_resolves_struct_scoped_alias_in_lowered_method():
    code = """
    struct Helper {
      template <typename U>
      static void apply(U value) { U copy = value; }
    };

    struct Wrapper {
      using HelperAlias = Helper;

      template <typename U>
      void apply(U value) { U copy = value; }

      void run(float value) {
        HelperAlias::apply(value);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      Wrapper wrapper;
      wrapper.run(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Helper__apply__float(value)" in output
    assert "void Helper__apply__float(float value)" in output
    assert "HelperAlias::apply" not in output
    assert "Wrapper__apply" not in output


@pytest.mark.parametrize(
    "alias_declaration",
    ["using elem_type = T;", "typedef T elem_type;"],
)
def test_preprocessor_resolves_struct_scoped_aliases_in_explicit_pointer_casts(
    alias_declaration,
):
    code = """
    template <typename T>
    struct Tile {
      ALIAS_DECLARATION
      elem_type values[4];

      thread elem_type* elems() {
        return (thread elem_type*)values;
      }

      const thread elem_type* const_elems() const {
        return reinterpret_cast<const thread elem_type*>(values);
      }
    };

    Tile<float> float_tile;
    Tile<int> int_tile;
    """.replace("ALIAS_DECLARATION", alias_declaration)

    output = MetalPreprocessor().preprocess(code)
    float_helper = output.split("Tile_float__elems", 1)[1].split("}", 1)[0]
    int_helper = output.split("Tile_int__elems", 1)[1].split("}", 1)[0]

    assert "return (thread float*)self.values;" in output
    assert "reinterpret_cast<const thread float*>(self.values)" in output
    assert "return (thread int*)self.values;" in output
    assert "reinterpret_cast<const thread int*>(self.values)" in output
    assert output.count("thread elem_type*") == 4
    assert "elem_type" not in float_helper
    assert "thread int*" not in float_helper
    assert "elem_type" not in int_helper
    assert "thread float*" not in int_helper


@pytest.mark.parametrize(
    ("initializer", "expected"),
    [("elem_type(0)", "float2(0)"), ("elem_type{0}", "float2{0}")],
)
def test_preprocessor_resolves_struct_scoped_alias_constructor_casts(
    initializer,
    expected,
):
    code = """
    struct Tile {
      using elem_type = float2;
      elem_type values[2];

      void clear() {
        values[0] = INITIALIZER;
      }
    };

    kernel void k(device float2* output [[buffer(0)]]) {
      Tile tile;
      tile.clear();
      output[0] = tile.values[0];
    }
    """.replace("INITIALIZER", initializer)

    output = MetalPreprocessor().preprocess(code)
    clear_helper = output.split("void Tile__clear", 1)[1].split(";", 1)[0]

    assert expected in clear_helper
    assert "elem_type" not in clear_helper


def test_preprocessor_preserves_qualified_and_shadowed_alias_constructor_casts():
    code = """
    struct Other {
      using elem_type = int;
    };

    struct Tile {
      using elem_type = float;

      float convert(float value) {
        using elem_type = half;
        return float(elem_type(value)) + float(Other::elem_type(value));
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      Tile tile;
      output[0] = tile.convert(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)
    helper = output.split("float Tile__convert", 1)[1].split("}", 1)[0]

    assert "elem_type(value)" in helper
    assert "Other::elem_type(value)" in helper


def test_preprocessor_preserves_local_alias_shadow_in_explicit_cast():
    code = """
    struct Wrapper {
      using value_type = float;

      int cast(int value) {
        using value_type = int;
        float owner_value = static_cast<Wrapper::value_type>(value);
        return static_cast<value_type>(value) + int(owner_value);
      }
    };

    Wrapper wrapper;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using value_type = int;" in output
    assert "static_cast<float>(value)" in output
    assert "static_cast<value_type>(value)" in output


def test_preprocessor_resolves_struct_scoped_aliases_in_template_helper_calls():
    code = """
    template <typename T>
    T convert(T value) { return value; }

    template <typename T>
    struct Reader {
      using scalar_type = T;

      scalar_type read(scalar_type value) {
        return convert<scalar_type>(value);
      }

      scalar_type read_shadowed(scalar_type value) {
        using scalar_type = int;
        return T(convert<scalar_type>(int(value)));
      }
    };

    Reader<half> reader;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "return convert_half(value);" in output
    assert "return half(convert_int(int(value)));" in output
    assert "half convert_half(half value)" in output
    assert "int convert_int(int value)" in output
    assert "convert_scalar_type" not in output


def test_preprocessor_resolves_qualified_owner_alias_with_pointer_target():
    code = """
    template <typename T>
    struct Tile {
      typedef const thread T* elem_ptr;
      T values[4];

      elem_ptr elems() const {
        return (Tile<T>::elem_ptr)values;
      }
    };

    Tile<float> float_tile;
    Tile<int> int_tile;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "return (const thread float*)self.values;" in output
    assert "return (const thread int*)self.values;" in output
    assert "Tile_float::elem_ptr" not in output
    assert "Tile_int::elem_ptr" not in output


def test_preprocessor_expands_struct_owned_alias_templates():
    code = """
    struct BaseFrag {
      static constexpr short kElems = 4;

      template <typename U>
      using dtype_frag_t = typename metal::vec<U, kElems>;

      template <typename T>
      static dtype_frag_t<T> make(T value) {
        dtype_frag_t<T> result;
        result[0] = value;
        return result;
      }
    };

    kernel void vector_alias(
        device float* float_output [[buffer(0)]],
        device int* int_output [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
      BaseFrag::dtype_frag_t<float> float_value = BaseFrag::make<float>(1.0f);
      BaseFrag::dtype_frag_t<int> int_value = BaseFrag::make<int>(2);
      float_output[gid] = float_value[0];
      int_output[gid] = int_value[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using dtype_frag_t = typename metal::vec<U, kElems>;" in output
    assert "metal::vec<float,4> float_value" in output
    assert "metal::vec<int,4> int_value" in output
    assert "metal::vec<float,4> BaseFrag__make__float" in output
    assert "metal::vec<int,4> BaseFrag__make__int" in output
    assert "metal::vec<float,4> result" in output
    assert "metal::vec<int,4> result" in output
    assert "BaseFrag::dtype_frag_t<float>" not in output
    assert "BaseFrag::dtype_frag_t<int>" not in output


def test_preprocessor_expands_alias_template_defaults_from_owner_constants():
    code = """
    struct BaseFrag {
      static constexpr short kElems = 4;

      template <typename U, short N = kElems>
      using frag_t = metal::vec<U, N>;

      frag_t<float> values;
    };

    kernel void vector_alias(
        device float* output [[buffer(0)]],
        uint gid [[thread_position_in_grid]]) {
      BaseFrag::frag_t<float> value;
      output[gid] = value[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "metal::vec<float,4> value" in output
    assert "BaseFrag::frag_t<float>" not in output


def test_preprocessor_expands_alias_templates_exposed_by_owner_aliases():
    preprocessor = MetalPreprocessor()
    definitions = preprocessor._find_concrete_struct_definitions("""
        struct BaseFrag {
          static constexpr short kFragRows = 16;
          static constexpr short kFragCols = 16;
          static constexpr short kElems = (kFragRows * kFragCols) / 32;

          template <typename U>
          using dtype_frag_t = typename metal::vec<U, kElems>;
        };

        struct Tile {
          using Frag = BaseFrag;
          typedef typename Frag::template dtype_frag_t<float> frag_type;
        };
        """)
    structs = {definition.name: definition for definition in definitions}

    resolved = preprocessor._canonicalize_struct_scoped_type(
        "thread frag_type&",
        structs["Tile"],
        structs,
    )

    assert resolved == "thread metal::vec<float,8>&"


def test_preprocessor_keeps_alias_template_chains_with_the_declaring_owner():
    code = """
    struct Producer {
      template <typename U> using storage_t = metal::vec<U, 2>;
      template <typename U> using value_t = storage_t<U>;
    };

    struct Consumer {
      template <typename U> using storage_t = metal::vec<U, 3>;
      Producer::value_t<float> value;
    };
    """

    output = MetalPreprocessor().preprocess(code)

    assert "metal::vec<float,2> value" in output
    assert "metal::vec<float,3> value" not in output
    assert "Producer::storage_t<float>" not in output


def test_preprocessor_disambiguates_same_named_alias_template_owners():
    code = """
    namespace first {
    struct Frag {
      static constexpr short kElems = 2;
      template <typename U> using value_t = metal::vec<U, kElems>;
    };
    }

    namespace second {
    struct Frag {
      static constexpr short kElems = 3;
      template <typename U> using value_t = metal::vec<U, kElems>;
    };
    }

    first::Frag::value_t<float> first_value;
    second::Frag::value_t<float> second_value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "metal::vec<float,2> first_value" in output
    assert "metal::vec<float,3> second_value" in output


def test_preprocessor_expands_alias_template_with_qualified_owner_constant():
    code = """
    struct Frag {
      static constexpr short kElems = 4;
      template <typename U>
      using value_t = metal::vec<U, Frag::kElems>;
    };

    Frag::value_t<float> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "metal::vec<float,4> value" in output


def test_preprocessor_expands_alias_template_with_fully_qualified_owner_constant():
    code = """
    namespace shapes {
    struct Frag {
      static constexpr short kElems = 4;
      template <typename U>
      using value_t = metal::vec<U, shapes::Frag::kElems>;
    };
    }

    shapes::Frag::value_t<float> value;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "metal::vec<float,4> value" in output


def test_preprocessor_records_struct_aliases_and_method_const_qualification():
    pp = MetalPreprocessor()
    definitions = pp._find_concrete_struct_definitions("""
        struct Base {};
        struct Wrapper {
          using BaseAlias = Base;
          typedef float value_type;
          float value() const { return 1.0; }
        };
        """)

    wrapper = next(item for item in definitions if item.name == "Wrapper")

    assert wrapper.type_aliases == {"BaseAlias": "Base", "value_type": "float"}
    assert len(wrapper.methods) == 1
    assert wrapper.methods[0].name == "value"
    assert wrapper.methods[0].is_const is True


def test_preprocessor_lowers_value_only_nested_template_member_call():
    code = """
    struct Frag {
      template <typename T>
      using dtype_frag_t = T;

      template <typename T>
      static T load(dtype_frag_t<T> value, const device T* src) {
        return value + src[0];
      }

      template <typename T>
      static void store(dtype_frag_t<T> value, device T* dst) {
        dst[0] = value;
      }
    };

    struct Index {
      static constexpr int value = 0;
    };

    struct Tile {
      using FragType = Frag;
      typedef typename FragType::template dtype_frag_t<half> frag_type;
      frag_type values[4];

      template <int I>
      frag_type frag_at() {
        return values[I];
      }

      template <int I>
      frag_type frag_at() const {
        return values[I];
      }

      template <typename U>
      void load(const device U* src) {
        Index index;
        values[0] = FragType::load(frag_at<index.value>(), src);
      }

      template <typename U>
      void store(device U* dst) const {
        Index index;
        FragType::store(frag_at<index.value>(), dst);
      }
    };

    kernel void k(
        const device half* input [[buffer(0)]],
        device half* output [[buffer(1)]]) {
      Tile tile;
      tile.load(input);
      tile.store(output);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Tile__frag_at__runtime_values__int(self, index.value)" in output
    assert "Tile__frag_at__runtime_values__int__const(self, index.value)" in output
    assert "half Tile__frag_at__runtime_values__int(thread Tile& self, int I)" in output
    assert (
        "half Tile__frag_at__runtime_values__int__const"
        "(thread const Tile& self, int I)" in output
    )
    assert "half Frag__load__half(half value, const device half* src)" in output
    assert "void Frag__store__half(half value, device half* dst)" in output
    assert "Frag::dtype_frag_t<half>" not in output
    assert "Frag__load__half(" in output
    assert "Frag__store__half(" in output
    assert "frag_at<" not in output
    assert "FragType::load" not in output


def test_preprocessor_does_not_runtime_lower_compile_time_template_body():
    pp = MetalPreprocessor()
    definitions = pp._find_concrete_struct_definitions("""
        struct Tile {
          template <int I>
          int select() {
            if constexpr (I == 0) { return 1; }
            return 2;
          }
        };
        """)
    method = definitions[0].template_methods[0]

    assert pp._runtime_value_template_method_is_safe(method, ["index.value"]) is False


def test_preprocessor_instantiates_template_method_from_typed_local_arg():
    # The argument is a bare local declared `half v = ...;` so the method
    # instantiates with T=half.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device half* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        half v = out[i];
        out[i] = op.reduce(v);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "half Sum__reduce__half(thread Sum& self [[maybe_unused]], half val)" in output
    )
    assert "Sum__reduce__half(op, v)" in output


def test_preprocessor_instantiates_template_method_from_generic_vector_local():
    code = """
    struct BaseFrag {
      template <typename T>
      static T first(const thread metal::vec<T, 4>& value) {
        return value.x;
      }
    };

    kernel void k(device float* out [[buffer(0)]]) {
      metal::vec<float, 4> value = metal::vec<float, 4>{1.0, 2.0, 3.0, 4.0};
      out[0] = BaseFrag::first(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "float BaseFrag__first__float(" in output
    assert "BaseFrag__first__float(value)" in output
    assert "BaseFrag::first" not in output


@pytest.mark.parametrize(
    ("type_text", "expected"),
    [
        ("metal::vec<float, 4>", ("float", 4)),
        ("::metal::vec<float, (4)>", ("float", 4)),
        ("vec<int, 8>", ("int", 8)),
        ("metal::vec<T, 4>", None),
        ("metal::vec<float, N>", None),
        ("metal::vec<float, 0>", None),
        ("metal::vec<float>", None),
    ],
)
def test_preprocessor_recognizes_only_concrete_generic_vector_types(
    type_text, expected
):
    assert MetalPreprocessor()._scalar_and_width(type_text) == expected


def test_preprocessor_does_not_resolve_types_from_future_declarations():
    declarations = {"value": [(40, "float"), (80, "int")]}
    preprocessor = MetalPreprocessor()

    assert preprocessor._resolve_declared_type_at(declarations, "value", 20) is None
    assert preprocessor._resolve_declared_type_at(declarations, "value", 60) == "float"
    assert preprocessor._resolve_declared_type_at(declarations, "value", 100) == "int"


def reference_resolve_declared_type_at(declarations, name, position):
    best = None
    for decl_position, declared_type in declarations.get(name) or []:
        if decl_position > position:
            break
        scope = getattr(declared_type, "scope", None)
        if scope is not None and not scope[0] <= position < scope[1]:
            continue
        best = declared_type
    return best


@pytest.mark.parametrize("seed", range(12))
def test_preprocessor_resolves_nearest_active_declaration_like_linear_scan(seed):
    # Declarations are position-ordered, so the lookup bisects to the nearest
    # preceding entry and walks back past bindings whose scope is inactive.
    # Equal offsets, scoped and unscoped bindings, and positions before, on and
    # after every declaration must resolve as the full linear scan resolves.
    rng = random.Random(seed)
    entries = []
    for _ in range(rng.randint(0, 40)):
        offset = rng.randint(0, 200)
        if rng.random() < 0.6:
            start = offset + rng.randint(0, 5)
            declared = _MetalAddressableValueType(
                rng.choice(["float", "int", "uint2"]),
                scope=(start, start + rng.randint(0, 60)),
            )
        elif rng.random() < 0.5:
            declared = _MetalAddressableValueType("half")
        else:
            declared = rng.choice(["float", "S", "S*"])
        entries.append((offset, declared))
    entries.sort(key=lambda item: item[0])
    declarations = {"value": entries}
    preprocessor = MetalPreprocessor()
    for position in range(-1, 270):
        resolved = preprocessor._resolve_declared_type_at(
            declarations, "value", position
        )
        expected = reference_resolve_declared_type_at(declarations, "value", position)
        assert resolved is expected
    assert preprocessor._resolve_declared_type_at(declarations, "other", 50) is None


def test_preprocessor_instantiates_template_operator_call_from_typed_local():
    # A template `operator()` is instantiated from the call-site argument types;
    # the struct template parameter U is materialized first, the method's own
    # template parameter T binds from the second argument.
    code = """
    template <typename U>
    struct Op { template <typename T> U operator()(U a, T b){ return a + b; } };

    [[kernel]] void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Op<float> op;
        float acc = out[i];
        float x = in[i];
        out[i] = op(acc, x);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "struct Op_float {" in output
    assert (
        "float Op_float__operator_call__float(thread Op_float& self [[maybe_unused]], "
        "float a, float b)" in output
    )
    assert "Op_float__operator_call__float(op, acc, x)" in output
    # No dangling functor call survives.
    assert "= op(" not in output


def test_preprocessor_instantiates_template_operator_call_from_temporary_functor():
    code = """
    struct Select {
      template <typename T>
      T operator()(bool condition, T x, T y) {
        return condition ? x : y;
      }
    };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        float x = out[i];
        out[i] = Select{}(true, x, 1.0);
        out[i] = Select()(false, x, 2.0);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "float Select__operator_call__float(thread Select& self [[maybe_unused]], bool condition, "
        "float x, float y)"
    ) in output
    assert (
        "float Select__operator_call__float__temporary(bool condition, "
        "float x, float y)"
    ) in output
    assert "Select__operator_call__float__temporary(true, x, 1.0)" in output
    assert "Select__operator_call__float__temporary(false, x, 2.0)" in output
    assert "Select{}(" not in output
    assert "Select()(" not in output


def test_preprocessor_reconstructs_materialized_array_parameter_declarator():
    # Reduced from quantized.metal's ``dequantize<U, N, bits>`` helper after
    # call inference binds its final type parameter to a thread-local array.
    code = """
    template <typename U, int N, typename W>
    inline void decode(U scale, W output) {
      for (int i = 0; i < N; ++i) {
        output[i] = scale;
      }
    }

    void run(device float* out) {
      float values[8];
      decode<float, 8, float[8]>(1.0f, values);
      out[0] = values[0];
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "inline void decode_float_8_float_8(float scale, float output[8])" in output
    assert "float[8] output" not in output
    assert "decode_float_8_float_8(1.0f, values);" in output
    ast = MetalParser(MetalLexer(output, preprocess=False).tokenize()).parse()
    assert ast is not None


def test_preprocessor_infers_materialized_free_template_call_argument():
    # MLX reduce materializes ``cast_to<U>(in[i])`` before lowering the
    # reduction functor.  The renamed helper remains an exact typed expression,
    # so its substituted return type must participate in conservative member
    # template deduction rather than producing a false un-inferable failure.
    code = """
    template <typename U, typename T>
    inline U cast_to(T value) { return static_cast<U>(value); }

    template <typename U>
    struct ReduceOp {
      template <typename T>
      U operator()(T value, U total) { return U(value) + total; }
    };

    template <typename T, typename U, typename Op>
    [[kernel]] void reduce(
        const device T* in [[buffer(0)]],
        device U* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
      Op op;
      U total = U(0);
      out[i] = op(cast_to<U, T>(in[i]), total);
    }

    template [[host_name("reduce_float32")]] [[kernel]]
    decltype(reduce<float, float, ReduceOp<float>>)
        reduce<float, float, ReduceOp<float>>;
    """

    preprocessor = MetalPreprocessor()
    selected = preprocessor._materialize_project_template_instantiations(
        code,
        fail_closed_static_assertions=True,
        host_names={"reduce_float32"},
    )
    selected = preprocessor._materialize_explicit_template_function_calls(selected)
    assert (
        preprocessor._known_member_function_return_types["cast_to_float_float"]
        == "float"
    )
    selected = preprocessor._materialize_explicit_template_struct_instantiations(
        selected
    )
    output = preprocessor._lower_struct_member_functions(selected)

    assert "float cast_to_float_float(float value)" in output
    assert (
        "float ReduceOp_float__operator_call__float("
        "thread ReduceOp_float& self [[maybe_unused]], float value, float total)"
    ) in output
    assert (
        "ReduceOp_float__operator_call__float(" "op, cast_to_float_float(in[i]), total)"
    ) in output
    assert "could not be inferred" not in output


def test_preprocessor_lowers_temporary_functor_call_with_arithmetic_and_functor_argument():
    # Regression: a template member method called with an argument that is a
    # BINARY ARITHMETIC expression built from complex-typed values and a NESTED
    # functor construction-and-call -- `Log{}(x + i * Sqrt{}(1.0 - x * x))`, the
    # exact shape MLX's complex arccos/arcsin/arctan feed to Log -- must lower.
    # Previously this clean-failed with "could not be inferred conservatively"
    # because argument inference handled neither the enclosing out-of-line
    # `operator()` parameter, the `auto` construction-initialized local, the
    # arithmetic operators, nor the `Sqrt{}(...)` functor-call result type. The
    # inference is now general enough that the outer call resolves to the concrete
    # `complex64_t operator()` overload and lowers to a free function.
    code = """
    struct complex64_t { float real; float imag; };

    constexpr complex64_t operator+(complex64_t a, complex64_t b) {
      return {a.real + b.real, a.imag + b.imag};
    }
    constexpr complex64_t operator-(float a, complex64_t b) {
      return {a - b.real, -b.imag};
    }
    constexpr complex64_t operator*(complex64_t a, complex64_t b) {
      return {a.real * b.real - a.imag * b.imag, a.real * b.imag + a.imag * b.real};
    }

    struct Sqrt {
      template <typename T>
      T operator()(T x) { return metal::precise::sqrt(x); }
      complex64_t operator()(complex64_t x) { return {x.real, x.imag}; }
    };

    struct Log {
      template <typename T>
      T operator()(T x) { return metal::precise::log(x); }
      complex64_t operator()(complex64_t x) { return {x.real, x.imag}; }
    };

    struct ArcCos {
      template <typename T>
      T operator()(T x) { return metal::precise::acos(x); }
      complex64_t operator()(complex64_t x);
    };

    complex64_t ArcCos::operator()(complex64_t x) {
      auto i = complex64_t{0.0, 1.0};
      auto y = Log{}(x + i * Sqrt{}(1.0 - x * x));
      return {y.imag, -y.real};
    }

    [[kernel]] void k(
        device const complex64_t* in [[buffer(0)]],
        device complex64_t* out [[buffer(1)]],
        uint gid [[thread_position_in_grid]]) {
        ArcCos op;
        out[gid] = op(in[gid]);
    }
    """

    # A single un-inferable argument would raise MetalStructMethodError out of
    # preprocess(); reaching an output at all means the argument was inferred.
    output = MetalPreprocessor().preprocess(code)

    # The outer `Log{}(...)` temporary functor call lowered to a free function;
    # no dangling `Log{}(` temporary and no un-inferred failure survive.
    assert "Log__operator_call__temporary(" in output
    assert "Log{}(" not in output
    assert "Sqrt{}(" not in output
    assert "could not be inferred" not in output
    assert (
        "Log__operator_call__temporary("
        "x + i * Sqrt__operator_call__temporary(1.0 - x * x))"
    ) in output
    assert output.count("Sqrt__operator_call__temporary(1.0 - x * x)") == 1
    # The complex `Sqrt`/`Log` operator() overloads were emitted as free
    # functions (the argument resolved to the concrete complex overload).
    assert (
        "complex64_t Log__operator_call(thread Log& self [[maybe_unused]], complex64_t x)"
        in output
    )
    assert (
        "complex64_t Sqrt__operator_call(thread Sqrt& self [[maybe_unused]], complex64_t x)"
        in output
    )


def test_preprocessor_materializes_boolean_constrained_free_operator():
    code = """
    template <typename T> struct Box { T value; };
    template <typename T>
    static constexpr constant bool is_box_v = false;
    template <typename T>
    static constexpr constant bool is_box_v<Box<T>> = true;
    template <typename From, typename To>
    static constexpr constant bool is_lane_convertible_v =
        is_convertible_v<From, To> ||
        (is_same_v<To, bfloat16_t> && is_convertible_v<From, float>);

    template <
        typename T,
        typename U,
        enable_if_t<!is_box_v<U> && is_lane_convertible_v<U, T>, bool> = true>
    constexpr Box<T> operator+(U scalar, Box<T> value) {
      return {static_cast<T>(scalar) + value.value};
    }

    kernel void add_scalar(device float* out [[buffer(0)]], float scalar) {
      Box<float> value{1.0f};
      auto result = scalar + value;
      out[0] = result.value;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "Box_float crosstl_metal_operator_add__float__Box_float("
        "float scalar, Box_float value)" in output
    )
    assert "return {static_cast<float>(scalar) + value.value};" in output
    assert "auto result = scalar + value;" in output
    assert output.count("crosstl_metal_operator_add__float__Box_float") == 1


def test_preprocessor_materializes_dependent_free_operator_call():
    code = """
    template <typename T> struct Box { T real; T imag; };

    template <typename T>
    constexpr bool operator>(Box<T> a, Box<T> b) {
      return a.real > b.real || (a.real == b.real && a.imag > b.imag);
    }

    template <typename T>
    constexpr bool operator<(Box<T> a, Box<T> b) {
      return operator>(b, a);
    }

    kernel void compare_boxes(device bool* out [[buffer(0)]]) {
      Box<float> left{1.0f, 2.0f};
      Box<float> right{2.0f, 1.0f};
      out[0] = left < right;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    greater = "crosstl_metal_operator_greater__Box_float__Box_float"
    less = "crosstl_metal_operator_less__Box_float__Box_float"
    assert f"bool {greater}(Box_float a, Box_float b)" in output
    assert f"bool {less}(Box_float a, Box_float b)" in output
    assert f"return {greater}(b, a);" in output
    assert "return operator>(b, a);" not in output


def test_preprocessor_infers_materialized_aggregate_alias_for_auto_functor_call():
    code = """
    template <typename T> struct Box { T value; };
    using BoxAlias = Box<float>;

    struct Identity {
      BoxAlias operator()(BoxAlias value) { return value; }
    };

    kernel void use_alias(device float* out [[buffer(0)]]) {
      auto value = BoxAlias{1.0f};
      auto result = Identity{}(value);
      out[0] = result.value;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "using BoxAlias = Box_float;" in output
    assert "auto value = BoxAlias{1.0f};" in output
    assert "auto result = Identity__operator_call__temporary(value);" in output
    assert "BoxAlias Identity__operator_call__temporary(BoxAlias value)" in output
    assert "Identity{}(value)" not in output


def test_preprocessor_prunes_unselected_out_of_line_member_overload():
    code = """
    struct complex64_t { float real; float imag; };

    complex64_t opaque(complex64_t value) { return value; }

    struct Log {
      template <typename T>
      T operator()(T value) thread { return value; }
    };

    struct ArcCos {
      template <typename T>
      T operator()(T value) thread { return value; }
      complex64_t operator()(complex64_t value) thread;
    };

    complex64_t ArcCos::operator()(complex64_t value) thread {
      return Log{}(opaque(value));
    }

    float apply_arccos(float value) {
      return ArcCos{}(value);
    }

    [[kernel]] void selected(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      out[0] = apply_arccos(in[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "ArcCos__operator_call__float__temporary(value)" in output
    assert "out[0] = apply_arccos(in[0]);" in output
    assert "return Log{}(opaque(value));" in output

    repeated_output = MetalPreprocessor()._lower_struct_member_functions(output)
    assert "ArcCos__operator_call__float__temporary(value)" in repeated_output
    assert "return Log{}(opaque(value));" in repeated_output


def test_preprocessor_reachable_out_of_line_member_overload_fails_closed():
    code = """
    struct complex64_t { float real; float imag; };

    // Overloads with different results leave the argument's type unknown.
    complex64_t opaque(complex64_t value) { return value; }
    float opaque(float value) { return value; }

    struct Log {
      template <typename T>
      T operator()(T value) thread { return value; }
    };

    struct ArcCos {
      template <typename T>
      T operator()(T value) thread { return value; }
      complex64_t operator()(complex64_t value) thread;
    };

    complex64_t ArcCos::operator()(complex64_t value) thread {
      return Log{}(opaque(value));
    }

    [[kernel]] void selected(
        device const complex64_t* in [[buffer(0)]],
        device complex64_t* out [[buffer(1)]]) {
      out[0] = ArcCos{}(in[0]);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.struct_name == "Log"
    assert error.method_name == "operator()"
    assert error.requested_signature == "Log(opaque(value))"


def test_reachable_function_spans_select_receiver_qualified_member_overload():
    code = """
    struct Operation {
      template <typename T>
      T fallback(T value) thread { return value; }
      float evaluate(float value) thread;
      float evaluate(float value) const thread;
    };

    float Operation::evaluate(float value) thread {
      return value + 1.0;
    }

    float Operation::evaluate(float value) const thread {
      return value - 1.0;
    }

    [[kernel]] void selected(device float* out [[buffer(0)]]) {
      const Operation operation;
      out[0] = operation.evaluate(2.0);
    }
    """
    preprocessor = MetalPreprocessor()

    reachable = preprocessor._reachable_function_spans(
        code,
        preprocessor._find_template_declaration_spans(code),
    )

    assert reachable is not None
    reachable_source = "\n".join(code[start:end] for start, end in reachable)
    assert "return value - 1.0;" in reachable_source
    assert "return value + 1.0;" not in reachable_source


def test_reachable_function_spans_preserve_namespace_qualified_free_call():
    code = """
    namespace operations {
    float evaluate(float value) {
      return value + 1.0;
    }
    }

    [[kernel]] void selected(device float* out [[buffer(0)]]) {
      out[0] = operations::evaluate(2.0);
    }
    """
    preprocessor = MetalPreprocessor()

    reachable = preprocessor._reachable_function_spans(code, [])

    assert reachable is not None
    reachable_source = "\n".join(code[start:end] for start, end in reachable)
    assert "return value + 1.0;" in reachable_source


def test_preprocessor_defers_temporaries_for_declared_out_of_line_call_operators():
    code = """
    struct complex64_t { float real; float imag; };

    struct Sqrt {
      complex64_t operator()(complex64_t x);
    };

    struct Log {
      complex64_t operator()(complex64_t x);
    };

    complex64_t Sqrt::operator()(complex64_t x) { return x; }
    complex64_t Log::operator()(complex64_t x) { return Sqrt{}(x); }

    complex64_t nested(complex64_t x) {
      return Log{}(Sqrt{}(x));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "complex64_t operator()(complex64_t x);" in output
    assert "return Log{}(Sqrt{}(x));" in output


def test_preprocessor_lowers_const_template_operator_on_stateless_temporary():
    code = """
    struct Identity {
      template <typename T>
      T operator()(T value) const { return value; }
    };

    kernel void k(device float* values [[buffer(0)]]) {
      values[0] = Identity{}(values[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert (
        "float Identity__operator_call__float("
        "thread const Identity& self [[maybe_unused]], float value)"
    ) in output
    assert "Identity__operator_call__float__temporary(values[0])" in output
    assert "Identity{}(" not in output


def test_preprocessor_keeps_both_side_effects_of_a_called_stateful_temporary():
    code = """
    int next_state();
    int next_value();

    struct AddState {
      int state;
      AddState(int value) : state(value) { observe(value); }
      int operator()(int value) const { return state + value; }
    };

    kernel void k(device int* values [[buffer(0)]]) {
      values[0] = AddState{next_state()}(next_value());
    }
    """

    output = MetalPreprocessor().preprocess(code)

    # The object is built before the arguments of its call are evaluated ([expr.call]/8).
    assert "values[0] = AddState{next_state()}.operator_call(next_value());" in output
    assert "int AddState__operator_call(" in output


@pytest.mark.parametrize("functor_name", ["Op", "missing_functor"])
def test_preprocessor_rejects_unresolved_temporary_functor_structured(functor_name):
    code = f"""
    kernel void k(device float* values [[buffer(0)]]) {{
      values[0] = {functor_name}()(values[0]);
    }}
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.struct_name == functor_name
    assert error.method_name == "operator()"
    assert error.reason == "temporary-functor-type-unresolved"
    assert error.requested_signature == f"{functor_name}()(values[0])"
    assert error.source_location["length"] == len(error.requested_signature)


def test_preprocessor_rejects_ambiguous_temporary_operator_overload_structured():
    code = """
    struct Convert {
      short operator()(short value) const { return value; }
      long operator()(long value) const { return value; }
    };

    kernel void k(device int* values [[buffer(0)]]) {
      values[0] = Convert{}(values[0]);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.struct_name == "Convert"
    assert error.method_name == "operator()"
    assert error.reason == "concrete-overload-ambiguous"
    assert error.requested_signature == "Convert::operator()(values[0])"
    assert error.source_location["length"] == len("(values[0])")


def test_preprocessor_selects_concrete_static_overload_by_callable_arity():
    code = """
    struct TransformNone_float_float {
      static float apply(float value) { return value; }
      static float apply(float value, float residual) {
        return value + residual;
      }
    };

    kernel void k(device float* values [[buffer(0)]]) {
      values[0] = TransformNone_float_float::apply(unresolved()[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "TransformNone_float_float__apply(unresolved()[0])" in output
    assert "TransformNone_float_float::apply" not in output


def test_preprocessor_counts_defaulted_parameters_as_callable_for_overload_selection():
    code = """
    struct Transform {
      static float apply(float value, float bias = 1.0f) {
        return value + bias;
      }
      static float apply(float value, float bias, float scale) {
        return value * scale + bias;
      }
    };

    kernel void k(device float* values [[buffer(0)]]) {
      values[0] = Transform::apply(unresolved()[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Transform__apply(unresolved()[0])" in output
    assert "Transform::apply" not in output


def test_preprocessor_keeps_defaulted_overload_viable_for_supplied_prefix():
    code = """
    struct Convert {
      static float apply(float value) { return value; }
      static float apply(float value, int bias = 0) {
        return value + float(bias);
      }
    };

    kernel void k(device float* values [[buffer(0)]]) {
      float value = values[0];
      values[0] = Convert::apply(value);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.reason == "concrete-overload-ambiguous"
    assert error.candidate_signatures == (
        "float apply(float value)",
        "float apply(float value, int bias = 0)",
    )


def test_preprocessor_rejects_same_arity_concrete_overloads_for_unknown_argument():
    code = """
    struct Convert {
      static float apply(short value) { return float(value); }
      static float apply(long value) { return float(value); }
    };

    kernel void k(device float* values [[buffer(0)]]) {
      values[0] = Convert::apply(unresolved()[0]);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.reason == "concrete-overload-ambiguous"
    assert error.requested_signature == "Convert::apply(unresolved()[0])"
    assert error.candidate_signatures == (
        "float apply(short value)",
        "float apply(long value)",
    )


def test_preprocessor_skips_calls_inside_residual_template_declarations():
    # After a template struct is materialized to a concrete struct (e.g.
    # `CumLogaddexp_float`), the ORIGINAL `template <typename U> struct
    # CumLogaddexp { ... }` declaration is left in the source with its template
    # parameter U still unbound. A functor call inside that residual template
    # body (`LogAddExp{}(a, static_cast<U>(b))`) references the unbound type U,
    # so its argument type cannot be inferred and it must NOT be lowered — only
    # the concrete materialized copy carries lowerable calls. The call-site
    # rewriter must therefore skip residual template declaration spans; otherwise
    # it descends into the template body and clean-fails with
    # "could not be inferred conservatively".
    code = """
    struct LogAddExp {
      template <typename T>
      T operator()(T x, T y) { return x + y; }
    };

    template <typename U>
    struct CumLogaddexp {
      template <typename T>
      U operator()(U a, T b) {
        return LogAddExp{}(a, static_cast<U>(b));
      }
    };

    template [[host_name("k_f")]] [[kernel]] void
    k<float, float, CumLogaddexp<float>>(
        const device float* in [[buffer(0)]],
        device float* out [[buffer(1)]]);

    template <typename T, typename U, typename Op>
    [[kernel]] void k(
        const device T* in [[buffer(0)]],
        device U* out [[buffer(1)]]) {
      Op op;
      out[0] = op(U(in[0]), in[1]);
    }
    """
    # Must not raise MetalStructMethodError for the residual template's call.
    output = MetalPreprocessor().preprocess(code)
    # The concrete instantiation is materialized and its call is lowerable.
    assert "CumLogaddexp_float" in output
    # The residual generic template declaration is left untouched.
    assert "template <typename U>" in output


def test_preprocessor_rewrites_temporary_functor_calls_inside_template_operator():
    code = """
    struct complex64_t {
      float real;
      float imag;
    };

    struct FloorDivide {
      template <typename T>
      T operator()(T x, T y) {
        return x / y;
      }
    };

    struct Remainder {
      template <typename T>
      T operator()(T x, T y) {
        return x % y;
      }
    };

    struct DivMod {
      template <typename T>
      metal::array<T, 2> operator()(T x, T y) {
        return {FloorDivide{}(x, y), Remainder{}(x, y)};
      }
    };

    [[kernel]] void k(
        device complex64_t* a [[buffer(0)]],
        device complex64_t* b [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
      DivMod op;
      auto out = op(a[i], b[i]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "FloorDivide__operator_call__complex64_t__temporary(x, y)" in output
    assert "Remainder__operator_call__complex64_t__temporary(x, y)" in output
    assert (
        "complex64_t FloorDivide__operator_call__complex64_t"
        "(thread FloorDivide& self [[maybe_unused]], complex64_t x, complex64_t y)"
    ) in output
    assert (
        "complex64_t Remainder__operator_call__complex64_t"
        "(thread Remainder& self [[maybe_unused]], complex64_t x, complex64_t y)"
    ) in output
    assert "FloorDivide{}(" not in output
    assert "Remainder{}(" not in output


def test_preprocessor_preserves_concrete_overload_identity_in_temporary_wrappers():
    code = """
    typedef bfloat bfloat16_t;

    struct FloorDivide {
      template <typename T>
      T operator()(T x, T y) {
        return x / y;
      }

      template <>
      half operator()(half x, half y) {
        return trunc(x / y);
      }

      template <>
      bfloat16_t operator()(bfloat16_t x, bfloat16_t y) {
        return x - y;
      }
    };

    kernel void run(
        device half* values [[buffer(0)]],
        uint index [[thread_position_in_grid]]) {
      half half_value = half(index + 2u);
      bfloat16_t bfloat_value = bfloat16_t(index + 2u);
      values[index * 2u] = FloorDivide{}(half_value, half(2.0h));
      values[index * 2u + 1u] = half(FloorDivide{}(
          bfloat_value, bfloat16_t(2.0h)));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    half_wrapper = "FloorDivide__operator_call__metal_overload_1__temporary"
    bfloat_wrapper = "FloorDivide__operator_call__metal_overload_2__temporary"
    assert f"{half_wrapper}(half_value, half(2.0h))" in output
    assert f"{bfloat_wrapper}(bfloat_value, bfloat16_t(2.0h))" in output
    assert (
        f"half {half_wrapper}(half x, half y) "
        "{ FloorDivide self; return FloorDivide__operator_call(self, x, y); }" in output
    )
    assert (
        f"bfloat16_t {bfloat_wrapper}(bfloat16_t x, bfloat16_t y) "
        "{ FloorDivide self; return FloorDivide__operator_call(self, x, y); }" in output
    )
    assert "FloorDivide__operator_call__half" not in output


def test_preprocessor_selects_unsigned_integral_sfinae_overload_for_bool():
    code = """
    struct complex64_t {
      float real;
      float imag;
    };

    struct Remainder {
      template <typename T>
      metal::enable_if_t<metal::is_integral_v<T> & !metal::is_signed_v<T>, T>
      operator()(T x, T y) {
        return x % y;
      }

      template <typename T>
      metal::enable_if_t<metal::is_integral_v<T> & metal::is_signed_v<T>, T>
      operator()(T x, T y) {
        return y;
      }

      template <typename T>
      metal::enable_if_t<!metal::is_integral_v<T>, T> operator()(T x, T y) {
        return x;
      }

      template <>
      complex64_t operator()(complex64_t x, complex64_t y) {
        return x % y;
      }
    };

    [[kernel]] void k(
        device bool* out [[buffer(0)]],
        device bool* a [[buffer(1)]],
        device bool* b [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
      Remainder op;
      out[i] = op(a[i], b[i]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "bool Remainder__operator_call__bool" in output
    assert "return x % y;" in output
    assert "return y;" not in output


def test_preprocessor_prefers_explicit_operator_specialization():
    code = """
    struct complex64_t {
      float real;
      float imag;
    };

    struct Remainder {
      template <typename T>
      metal::enable_if_t<metal::is_integral_v<T> & !metal::is_signed_v<T>, T>
      operator()(T x, T y) {
        return x;
      }

      template <typename T>
      metal::enable_if_t<!metal::is_integral_v<T>, T> operator()(T x, T y) {
        return y;
      }

      template <>
      complex64_t operator()(complex64_t x, complex64_t y) {
        return x % y;
      }
    };

    [[kernel]] void k(
        device complex64_t* out [[buffer(0)]],
        device complex64_t* a [[buffer(1)]],
        device complex64_t* b [[buffer(2)]],
        uint i [[thread_position_in_grid]]) {
      Remainder op;
      out[i] = op(a[i], b[i]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "complex64_t Remainder__operator_call" in output
    assert "return x % y;" in output
    assert "return y;" not in output


def test_preprocessor_prefers_out_of_line_explicit_member_specialization():
    code = """
    template <typename In, typename Out>
    struct Writer {
      Out write(In value) const thread {
        return value;
      }
    };

    template <>
    float Writer<float2, float>::write(float2 value) const thread {
      return value.x;
    }

    [[kernel]] void run(
        device float* scalar_out [[buffer(0)]],
        device float2* vector_out [[buffer(1)]]) {
      Writer<float2, float> scalar_writer;
      Writer<float2, float2> vector_writer;
      scalar_out[0] = scalar_writer.write(float2(3.0f, 4.0f));
      vector_out[0] = vector_writer.write(float2(5.0f, 6.0f));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    scalar_helper = output.split("float Writer_float2_float__write", 1)[1].split(
        "}", 1
    )[0]
    vector_helper = output.split("float2 Writer_float2_float2__write", 1)[1].split(
        "}", 1
    )[0]
    assert "return value.x;" in scalar_helper
    assert "return value;" not in scalar_helper
    assert "return value;" in vector_helper
    assert "return value.x;" not in vector_helper


def test_preprocessor_prefers_namespaced_explicit_call_operator_specialization():
    code = """
    namespace fft {
    template <typename T>
    struct Projector {
      T operator()(T value) const thread {
        return value;
      }
    };

    template <>
    float Projector<float>::operator()(float value) const thread {
      return value + 1.0f;
    }
    }

    [[kernel]] void run(device float* output [[buffer(0)]]) {
      thread fft::Projector<float> projector;
      output[0] = projector(3.0f);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    helper = output.split("float Projector_float__operator_call", 1)[1].split("}", 1)[0]
    assert "return value + 1.0f;" in helper
    assert "return value;" not in helper


def test_preprocessor_rejects_duplicate_explicit_member_specializations():
    code = """
    template <typename In, typename Out>
    struct Writer {
      Out write(In value) const thread {
        return value;
      }
    };

    template <>
    float Writer<float2, float>::write(float2 value) const thread {
      return value.x;
    }

    template <>
    float Writer<float2, float>::write(float2 value) const thread {
      return value.y;
    }

    Writer<float2, float> writer;
    """

    with pytest.raises(
        MetalTemplateSpecializationError,
        match="explicit member specialization is defined more than once",
    ):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_instantiates_static_template_method_from_literal():
    # A static template member method called as `S::m(literal)` instantiates from
    # the literal type and lowers WITHOUT a `self` parameter.
    code = """
    struct Maths { template <typename T> static T twice(T a){ return a + a; } };

    [[kernel]] void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        out[i] = Maths::twice(2.5f);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "float Maths__twice__float(float a)" in output
    assert re.search(r"\bMaths\s*(?:&\s*)?self\b", output) is None
    assert "Maths__twice__float(2.5f)" in output
    assert "Maths::twice" not in output


def test_preprocessor_materializes_static_template_helper_from_concrete_method():
    code = """
    template <typename T, int N>
    struct BlockKernel {
      template <typename U = T>
      static void load(const device T* src, thread U dst[N]) {
        for (int i = 0; i < N; ++i) {
          dst[i] = static_cast<U>(src[i]);
        }
      }

      template <typename U = T>
      static U zero() {
        return U(0);
      }

      static void run(const device T* src, device T* out) {
        thread T values[N];
        load(src, values);
        values[0] += zero();
        out[0] = values[0];
      }
    };

    [[kernel]] void k(
        const device float* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      BlockKernel<float, 4>::run(src, out);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void BlockKernel_float_4__load__float(" in output
    assert "float BlockKernel_float_4__zero__float()" in output
    assert "BlockKernel_float_4__load__float(src, values);" in output
    assert "BlockKernel_float_4__zero__float();" in output
    assert "BlockKernel_float_4__run(src, out);" in output
    # The only unqualified call left belongs to the deliberately retained
    # unspecialized template declaration.
    assert output.count("load(src, values)") == 1


_INTEGRAL_CONSTANT_TEST_CONTRACT = """
    template <typename T, T v>
    struct integral_constant {
      static constexpr T value = v;
    };

    template <int Value>
    using Int = integral_constant<int, Value>;

    template <int start, int stop, int step, typename F>
    constexpr void const_for_loop(F f) {
      if constexpr (start < stop) {
        constexpr auto index = Int<start>{};
        f(index);
        const_for_loop<start + step, stop, step, F>(f);
      }
    }
"""

_INTEGRAL_CONSTANT_MULTIPLY_CONTRACT = """
    template <typename T, T lhs, typename U, U rhs>
    constexpr auto operator*(
        integral_constant<T, lhs>, integral_constant<U, rhs>) {
      return integral_constant<decltype(lhs * rhs), lhs * rhs>{};
    }
"""


_INTEGRAL_CONSTANT_CONVERSION_MEMBERS = """
      using value_type = T;
      constexpr operator value_type() const noexcept { return value; }
"""


def _const_for_loop_preprocessor(
    *, with_multiply=True, with_conversion=False, **kwargs
):
    preprocessor = MetalPreprocessor(**kwargs)
    contract = _INTEGRAL_CONSTANT_TEST_CONTRACT
    if with_conversion:
        contract = contract.replace(
            "      static constexpr T value = v;",
            "      static constexpr T value = v;"
            + _INTEGRAL_CONSTANT_CONVERSION_MEMBERS,
        )
    if with_multiply:
        contract += _INTEGRAL_CONSTANT_MULTIPLY_CONTRACT
    preprocessor._configure_integral_constant_contracts(contract)
    return preprocessor


def test_const_for_loop_requires_verified_helper_contract():
    source = "const_for_loop<0, 2, 1>([&](auto index) { use(index.value); });"

    assert (
        MetalPreprocessor()._lower_concrete_const_for_loop_callbacks(source) == source
    )

    different_helper = _INTEGRAL_CONSTANT_TEST_CONTRACT.replace(
        "if constexpr (start < stop)", "if constexpr (start <= stop)"
    )
    preprocessor = MetalPreprocessor()
    preprocessor._configure_integral_constant_contracts(different_helper)

    assert not preprocessor._const_for_loop_contract_verified
    assert preprocessor._lower_concrete_const_for_loop_callbacks(source) == source


def test_const_for_loop_preserves_qualified_helper_calls():
    source = """other::const_for_loop<0, 2, 1>([&](auto row) {
      const_for_loop<0, 2, 1>([&](auto col) { use(row.value, col.value); });
    });"""

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert output == source


def test_const_for_loop_requires_verified_int_alias_contract():
    source = "const_for_loop<0, 2, 1>([&](auto index) { use(index.value); });"
    unrelated_int = _INTEGRAL_CONSTANT_TEST_CONTRACT.replace(
        "using Int = integral_constant<int, Value>;",
        "struct Int { static constexpr int value = Value + 1; };",
    )
    preprocessor = MetalPreprocessor()
    preprocessor._configure_integral_constant_contracts(unrelated_int)

    assert not preprocessor._int_alias_contract_verified
    assert not preprocessor._const_for_loop_contract_verified
    assert preprocessor._lower_concrete_const_for_loop_callbacks(source) == source

    verified = _const_for_loop_preprocessor()
    assert verified._integral_constant_type_parts("other::Int<4>") is None
    assert (
        verified._integral_constant_type_parts("other::integral_constant<int, 4>")
        is None
    )


def test_const_for_loop_requires_verified_integral_constant_value_contract():
    source = "const_for_loop<0, 2, 1>([&](auto index) { use(index.value); });"
    unrelated_constant = _INTEGRAL_CONSTANT_TEST_CONTRACT.replace(
        "static constexpr T value = v;", "static constexpr T value = v + 1;"
    )
    preprocessor = MetalPreprocessor()
    preprocessor._configure_integral_constant_contracts(unrelated_constant)

    assert not preprocessor._integral_constant_contract_verified
    assert not preprocessor._const_for_loop_contract_verified
    assert preprocessor._lower_concrete_const_for_loop_callbacks(source) == source


def test_const_for_loop_requires_exact_integral_constant_operator_contract():
    source = "const_for_loop<0, 2, 1>([&](auto index) { use(index * Int<4>{}); });"
    unrelated_operator = """
    template <typename T, T lhs, typename U, U rhs>
    constexpr auto operator*(
        integral_constant<T, lhs>, integral_constant<U, rhs>) {
      return integral_constant<int, 7>{};
    }
    """
    preprocessor = MetalPreprocessor()
    preprocessor._configure_integral_constant_contracts(
        _INTEGRAL_CONSTANT_TEST_CONTRACT
        + _INTEGRAL_CONSTANT_MULTIPLY_CONTRACT
        + unrelated_operator
    )

    assert "*" not in preprocessor._integral_constant_binary_operators
    assert preprocessor._lower_concrete_const_for_loop_callbacks(source) == source


def test_preprocessor_expands_nested_const_for_loop_in_template_member_ordered():
    code = _INTEGRAL_CONSTANT_TEST_CONTRACT + _INTEGRAL_CONSTANT_MULTIPLY_CONTRACT + """

    struct FragmentShape {
      static constexpr int RowStride = 4;
      static constexpr int ColStride = 1;
    };

    struct Fragment {
      template <typename U, typename Row, typename Col>
      METAL_FUNC static void load(const device U* src, Row row, Col col) {
        U value = src[row.value + col.value];
      }
    };

    struct ConcreteTile {
      static constexpr int Rows = 2;
      static constexpr int Cols = 2;
      static constexpr int RowStride = FragmentShape::RowStride;
      static constexpr int ColStride = FragmentShape::ColStride;

      template <typename U>
      METAL_FUNC void load(const device U* src) {
        const_for_loop<0, Rows, 1>([&](auto idx_row) {
          const_for_loop<0, Cols, 1>([&](auto idx_col) {
            Fragment::load(
                src,
                idx_row * Int<RowStride>{},
                idx_col * Int<ColStride>{});
          });
        });
      }
    };

    kernel void k(const device float* src [[buffer(0)]]) {
      ConcreteTile tile;
      tile.load(src);
    }
    """

    output = MetalPreprocessor().preprocess(code)
    expected = [
        (
            "Fragment__load__float_integral_constant_int_0_integral_constant_int_0",
            "integral_constant_int_0",
            "integral_constant_int_0",
        ),
        (
            "Fragment__load__float_integral_constant_int_0_integral_constant_int_1",
            "integral_constant_int_0",
            "integral_constant_int_1",
        ),
        (
            "Fragment__load__float_integral_constant_int_4_integral_constant_int_0",
            "integral_constant_int_4",
            "integral_constant_int_0",
        ),
        (
            "Fragment__load__float_integral_constant_int_4_integral_constant_int_1",
            "integral_constant_int_4",
            "integral_constant_int_1",
        ),
    ]

    calls = re.findall(r"(?m)^\s+(Fragment__load__[A-Za-z0-9_]+)\(src,$", output)
    definitions = re.findall(
        r"void (Fragment__load__[A-Za-z0-9_]+)\("
        r"const device float\* src, (integral_constant_int_\d+) row \[\[maybe_unused\]\], "
        r"(integral_constant_int_\d+) col \[\[maybe_unused\]\]\)",
        output,
    )

    assert calls == [name for name, _, _ in expected]
    assert definitions == expected
    # `idx_row * Int<RowStride>{}` multiplies two integral constants, so the
    # operator template's result `integral_constant<int, idx_row * 4>` is the
    # argument ([over.match.oper]); each call passes that folded constant.
    arguments = re.findall(
        r"Fragment__load__\w+\(src,\s*(\w+)\{\},\s*(\w+)\{\}\);", output
    )
    assert arguments == [(row, col) for _name, row, col in expected]
    assert "Int<(4)>{}" not in output and "Int<(1)>{}" not in output
    assert "src[0 + 0]" in output
    assert "src[0 + 1]" in output
    assert "src[4 + 0]" in output
    assert "src[4 + 1]" in output
    assert "row.value" not in output
    assert "col.value" not in output
    assert output.count("const_for_loop<") == 1
    assert "[&](auto" not in output
    assert "idx_row" not in output
    assert "idx_col" not in output
    assert "METAL_FUNC Fragment__load" not in output


def test_preprocessor_expands_const_for_loop_in_concrete_struct_specialization():
    code = _INTEGRAL_CONSTANT_TEST_CONTRACT + _INTEGRAL_CONSTANT_MULTIPLY_CONTRACT + """
    struct Fragment {
      template <typename U, typename Row, typename Col>
      static void load(const device U* src, Row row, Col col) {
        U value = src[row.value + col.value];
      }
    };

    template <typename T, int Rows_, int Cols_>
    struct Tile {
      static constexpr int Rows = Rows_;
      static constexpr int Cols = Cols_;

      template <typename U>
      void load(const device U* src) {
        const_for_loop<0, Rows, 1>([&](auto row) {
          const_for_loop<0, Cols, 1>([&](auto col) {
            Fragment::load(src, row * Int<4>{}, col * Int<1>{});
          });
        });
      }
    };

    kernel void k(const device float* src [[buffer(0)]]) {
      Tile<float, 2, 2> tile;
      tile.load(src);
    }
    """

    output = MetalPreprocessor().preprocess(code)
    calls = re.findall(
        r"(?m)^\s+Fragment__load__(?P<types>[A-Za-z0-9_]+)\(src,", output
    )

    assert "void Tile_float_2_2__load__float(" in output
    assert calls == [
        "float_integral_constant_int_0_integral_constant_int_0",
        "float_integral_constant_int_0_integral_constant_int_1",
        "float_integral_constant_int_4_integral_constant_int_0",
        "float_integral_constant_int_4_integral_constant_int_1",
    ]


def test_preprocessor_template_member_binding_drops_expression_reference():
    preprocessor = MetalPreprocessor()
    struct = preprocessor._find_concrete_struct_definitions("""
        struct Consumer {
          template <typename T>
          static void consume(thread T& value) { value = T(0); }
        };
        """)[0]
    method = struct.template_methods[0]

    bindings = preprocessor._bind_template_method_parameters(
        method,
        ["float&"],
        owner_struct=struct,
        structs_by_name={struct.name: struct},
    )

    assert bindings == {"T": "float"}


def test_preprocessor_explicit_template_binding_allows_untyped_parameter():
    preprocessor = MetalPreprocessor()
    struct = preprocessor._find_concrete_struct_definitions("""
        struct Consumer {
          template <typename T>
          static T consume(float untyped) { return T(untyped); }
        };
        """)[0]
    method = struct.template_methods[0]

    bindings = preprocessor._bind_template_method_parameters(
        method,
        [None],
        explicit_template_arguments=["int"],
        owner_struct=struct,
        structs_by_name={struct.name: struct},
    )

    assert bindings == {"T": "int"}


@pytest.mark.parametrize(
    ("outer_stop", "after_inner"),
    [
        ("2", "{ int idx_row = 1; out[0] = idx_row; }"),
        ("unresolved_stop", ""),
    ],
    ids=["shadowed-parameter", "unresolved-bounds"],
)
def test_preprocessor_preserves_whole_non_expandable_nested_const_for_loop(
    outer_stop, after_inner
):
    code = _INTEGRAL_CONSTANT_TEST_CONTRACT + """
    struct ConcreteTile {
      template <typename U>
      void load(device U* out) {
        const_for_loop<0, OUTER_STOP, 1>([&](auto idx_row) {
          const_for_loop<0, 2, 1>([&](auto idx_col) {
            out[idx_row.value * 2 + idx_col.value] = U(1);
          });
          AFTER_INNER
        });
      }
    };

    kernel void k(device float* out [[buffer(0)]]) {
      ConcreteTile tile;
      tile.load(out);
    }
    """
    code = code.replace("OUTER_STOP", outer_stop).replace("AFTER_INNER", after_inner)

    output = MetalPreprocessor().preprocess(code)

    assert "void ConcreteTile__load__float(" in output
    assert f"const_for_loop<0, {outer_stop}, 1>" in output
    assert output.count("const_for_loop<") == 3
    assert output.count("[&](auto") == 2
    assert output.count("out[idx_row.value * 2 + idx_col.value]") == 1
    assert "integral_constant<int, 0>{}" not in output


def test_const_for_loop_lowers_nested_callback_returns_to_iteration_escape():
    source = """const_for_loop<0, 2, 1>([&](auto row) {
      if (discard_row(row.value)) { return; }
      const_for_loop<0, 2, 1>([&](auto col) {
        if (discard_col(col.value)) { return; }
        int converted = base + col;
        store(row.value, converted);
      });
      after(row.value);
    });"""

    output = _const_for_loop_preprocessor(
        with_conversion=True
    )._lower_concrete_const_for_loop_callbacks(source)

    assert "const_for_loop<" not in output
    assert "return;" not in output
    assert output.count("do {") == 6
    assert output.count("break;") == 6
    assert output.count("while (false);") == 6
    assert output.count("int converted = base + 0;") == 2
    assert output.count("int converted = base + 1;") == 2
    assert "store(0, converted);" in output
    assert "store(1, converted);" in output
    assert "after(0);" in output
    assert "after(1);" in output


def test_const_for_loop_requires_verified_integral_constant_conversion():
    source = """const_for_loop<0, 2, 1>([&](auto idx) {
      use(offset + idx);
    });"""

    unverified = _const_for_loop_preprocessor(
        with_conversion=False
    )._lower_concrete_const_for_loop_callbacks(source)
    verified = _const_for_loop_preprocessor(
        with_conversion=True
    )._lower_concrete_const_for_loop_callbacks(source)

    assert unverified == source
    assert "const_for_loop<" not in verified
    assert "use(offset + 0);" in verified
    assert "use(offset + 1);" in verified


@pytest.mark.parametrize(
    "callback_body",
    [
        "return idx.value;",
        "for (int i = 0; i < 2; ++i) { if (i) { return; } }",
        "switch (idx.value) { case 0: return; default: break; }",
    ],
    ids=["value-return", "return-in-loop", "return-in-switch"],
)
def test_const_for_loop_preserves_unsupported_callback_return(callback_body):
    source = f"const_for_loop<0, 2, 1>([&](auto idx) {{ {callback_body} }});"

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert output == source


@pytest.mark.parametrize(
    "callback_body",
    [
        "auto nested = [idx](auto value) { return value; };",
        "auto nested = [&](auto idx) { return idx.value; };",
        "for (auto idx : values) { consume(idx); }",
        "consume(&idx);",
        "consume(&idx.value);",
    ],
    ids=[
        "nested-capture",
        "nested-shadow",
        "range-shadow",
        "address-taken",
        "value-address-taken",
    ],
)
def test_const_for_loop_preserves_unsafe_parameter_uses(callback_body):
    source = "const_for_loop<0, 2, 1>([&](auto idx) { " f"{callback_body}" " });"

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert output == source


def test_const_for_loop_parenthesizes_negative_value_substitutions():
    source = """const_for_loop<-1, 0, 1>([&](auto index) {
      use(x-index.value, -index.value);
    });"""

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert "use(x-(-1), -(-1));" in output


def test_integral_constant_parameter_substitution_preserves_nested_lambda_shadow():
    body = """auto nested = [](auto index) { use(index.value); };
    use(index.value);"""
    preprocessor = _const_for_loop_preprocessor()

    output = preprocessor._substitute_integral_constant_parameter_values(
        "integral_constant<int, -1> index", body
    )

    assert output == body


@pytest.mark.parametrize(
    "source",
    [
        "return const_for_loop<0, 2, 1>([&](auto idx) { use(idx.value); });",
        "(const_for_loop<0, 2, 1>([&](auto idx) { use(idx.value); }), 0);",
        "const_for_loop<2, 0, -1>([&](auto idx) { use(idx.value); });",
    ],
    ids=["return-expression", "comma-expression", "descending-step"],
)
def test_const_for_loop_preserves_unsupported_call_context(source):
    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert output == source


@pytest.mark.parametrize(
    "outer_bound",
    ["(N > 0 ? N : 0)", "(N >> 1)"],
    ids=["comparison", "right-shift"],
)
def test_const_for_loop_preserves_nested_callbacks_in_symbolic_expression_bounds(
    outer_bound,
):
    source = f"""const_for_loop<0, {outer_bound}, 1>(/* callback */ [&](auto row) {{
      const_for_loop<0, 2, 1>([&](auto col) {{
        use(row.value, col.value);
      }});
    }});"""

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert output == source


def test_const_for_loop_requires_proven_integral_constant_operator():
    source = "const_for_loop<0, 2, 1>([&](auto idx) { " "use(idx * Int<4>{});" " });"

    output = _const_for_loop_preprocessor(
        with_multiply=False
    )._lower_concrete_const_for_loop_callbacks(source)

    assert output == source


def test_const_for_loop_statement_context_skips_directives_and_comments():
    source = """
    #pragma clang loop unroll(full)
    // The directive and comment do not change statement context.
    const_for_loop<0, 2, 1>([&](auto idx) { use(idx.value); });
    """

    output = _const_for_loop_preprocessor()._lower_concrete_const_for_loop_callbacks(
        source
    )

    assert "const_for_loop<" not in output
    assert "use(0);" in output
    assert "use(1);" in output


def test_const_for_loop_expansion_budget_is_cumulative_for_nested_loops():
    source = """
    const_for_loop<0, 2, 1>([&](auto row) {
      const_for_loop<0, 2, 1>([&](auto col) {
        use(row.value, col.value);
      });
    });
    """
    exact = _const_for_loop_preprocessor(max_template_specializations=6)

    output = exact._lower_concrete_const_for_loop_callbacks(source)

    assert "const_for_loop<" not in output
    with pytest.raises(MetalTemplateSpecializationError) as exc_info:
        _const_for_loop_preprocessor(
            max_template_specializations=5
        )._lower_concrete_const_for_loop_callbacks(source)
    assert exc_info.value.required_work_items == 6
    assert "6 cumulative callback expansions requested" in str(exc_info.value)


def test_const_for_loop_expansion_budget_limits_nesting_depth():
    source = """
    const_for_loop<0, 1, 1>([&](auto row) {
      const_for_loop<0, 1, 1>([&](auto col) {
        use(row.value, col.value);
      });
    });
    """

    with pytest.raises(MetalTemplateSpecializationError, match="nesting depth 2"):
        _const_for_loop_preprocessor(
            max_template_specializations=8,
            max_expansion_depth=1,
        )._lower_concrete_const_for_loop_callbacks(source)


def test_const_for_loop_negative_values_have_distinct_specialization_names():
    code = _INTEGRAL_CONSTANT_TEST_CONTRACT + _INTEGRAL_CONSTANT_MULTIPLY_CONTRACT + """
    struct Sink {
      template <typename Index>
      static void take(Index index) { int value = index.value; }
    };
    struct Runner {
      void run() {
        const_for_loop<-1, 2, 1>([&](auto index) {
          Sink::take(index * Int<1>{});
        });
      }
    };
    kernel void k() { Runner runner; runner.run(); }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Sink__take__integral_constant_int_negative_1" in output
    assert "Sink__take__integral_constant_int_0" in output
    assert "Sink__take__integral_constant_int_1" in output
    assert "int value = (-1);" in output
    assert "int value = 0;" in output
    assert "int value = 1;" in output


def test_preprocessor_template_helper_deduction_precedes_default():
    code = """
    template <typename T, int N>
    struct BlockKernel {
      template <typename U = T>
      static void load(const device T* src, thread U dst[N]) {
        for (int i = 0; i < N; ++i) {
          dst[i] = static_cast<U>(src[i]);
        }
      }

      static void run(const device T* src, device half* out) {
        thread half values[N];
        load(src, values);
        out[0] = values[0];
      }
    };

    [[kernel]] void k(
        const device float* src [[buffer(0)]],
        device half* out [[buffer(1)]]) {
      BlockKernel<float, 4>::run(src, out);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void BlockKernel_float_4__load__half(" in output
    assert "thread half dst[4]" in output
    assert "BlockKernel_float_4__load__half(src, values);" in output
    assert "BlockKernel_float_4__load__float(" not in output


def test_preprocessor_materializes_explicit_static_template_helper_from_method():
    code = """
    template <typename T, int N>
    struct BlockKernel {
      template <typename U = T>
      static void load(const device T* src, thread U dst[N]) {
        for (int i = 0; i < N; ++i) {
          dst[i] = static_cast<U>(src[i]);
        }
      }

      static void run(const device T* src, device T* out) {
        thread T values[N];
        load<float>(src, values);
        out[0] = values[0];
      }
    };

    [[kernel]] void k(
        const device float* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      BlockKernel<float, 4>::run(src, out);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void BlockKernel_float_4__load__float(" in output
    assert "BlockKernel_float_4__load__float(src, values);" in output
    assert "BlockKernel_float_4__run(src, out);" in output
    assert output.count("load<float>(src, values)") == 1


def test_preprocessor_expands_omitted_template_member_defaults():
    code = """
    struct Tag {};
    struct Loader {
      float value;
      Loader(float input) : value(input) {}
    };

    struct Runner {
      using loader_t = Loader;

      template <bool Enabled>
      static float apply(
          thread loader_t& loader,
          float value,
          int bias = 2,
          Tag tag = {}) {
        return Enabled ? loader.value + value + bias : value;
      }

      static float run(float value) {
        thread loader_t loader(value);
        return apply<true>(loader, value);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      output[0] = Runner::run(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Runner__apply__true(loader, value, 2, Tag{})" in output
    assert "thread Loader& loader" in output
    assert "int bias, Tag tag)" in output
    assert "int bias = 2" not in output
    assert output.count("apply<true>(loader, value)") == 0

    repeated_output = MetalPreprocessor().preprocess(output)

    assert "Runner__apply__true(loader, value, 2, Tag{})" in repeated_output
    assert "loader_t loader" not in repeated_output


def test_preprocessor_materializes_reference_and_static_member_defaults():
    code = """
    struct Tag {};

    struct Runner {
      static constexpr int default_bias = 3;

      template <typename T>
      static T apply(
          T value,
          const Tag& tag = {},
          int bias = default_bias) {
        return value + T(bias);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      output[0] = Runner::apply(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Runner__apply__float(output[0], Tag{}, (3))" in output
    assert "const Tag& tag, int bias)" in output
    assert "const Tag&{}" not in output
    assert "bias = default_bias" not in output


def test_preprocessor_preserves_parameter_named_like_struct_alias():
    code = """
    struct Runner {
      using value_t = float;

      template <typename T>
      static T apply(float value_t, T input) {
        return input + T(value_t);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      output[0] = Runner::apply(output[0], output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Runner__apply__float(float value_t, float input)" in output
    assert "float float" not in output


def test_preprocessor_preserves_method_local_alias_shadowing_struct_alias():
    code = """
    struct Runner {
      using value_t = float;

      template <bool Enabled>
      static int apply(int input) {
        using value_t = int;
        value_t local = input;
        return Enabled ? local : input;
      }

      static int run(int input) {
        return apply<true>(input);
      }
    };

    kernel void k(device int* output [[buffer(0)]]) {
      output[0] = Runner::run(output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "int local = input" in output
    assert "float local = input" not in output


def test_preprocessor_rejects_omitted_required_template_member_parameter():
    code = """
    struct Runner {
      template <bool Enabled>
      static float apply(float value, int required, int bias = 2) {
        return Enabled ? value + required + bias : value;
      }

      static float run(float value) {
        return apply<true>(value);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      output[0] = Runner::run(output[0]);
    }
    """

    with pytest.raises(MetalStructMethodError):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_rejects_conflicting_explicit_member_template_binding():
    code = """
    struct Runner {
      template <typename T>
      static T convert(T value) {
        return value;
      }

      static float run(float value) {
        return convert<int>(value);
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      output[0] = Runner::run(output[0]);
    }
    """

    with pytest.raises(MetalStructMethodError, match="did not bind consistently"):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_resolves_qualified_struct_member_alias_for_template_call():
    code = """
    struct Loader {
      float value;
      Loader(float input) : value(input) {}
    };

    struct Runner {
      using loader_t = Loader;

      template <typename U>
      static U apply(thread loader_t& loader, U value, int bias = 2) {
        return loader.value + value + bias;
      }
    };

    kernel void k(device float* output [[buffer(0)]]) {
      using runner_t = Runner;
      using loader_t = typename runner_t::loader_t;
      thread loader_t loader(output[0]);
      output[0] = runner_t::apply(loader, output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Runner__apply__float(loader, output[0], 2)" in output
    assert "Runner__apply__float(thread Loader& loader" in output
    assert "runner_t::apply(loader, output[0])" not in output


def test_preprocessor_resolves_member_alias_from_materialization_provenance():
    code = """
    struct Owner {
      using value_t = Materialized_Value_with_tag;
    };

    void use_value() {
      using owner_t = Owner;
      using value_t = typename owner_t::value_t;
      value_t value{};
    }
    """
    preprocessor = MetalPreprocessor()
    structs = preprocessor._find_concrete_struct_definitions(code)
    structs_by_name = {struct.name: struct for struct in structs}
    struct_spans = [struct.span for struct in structs]
    preprocessor._materialized_struct_specializations["Materialized_Value_with_tag"] = (
        "Value",
        ("with-tag",),
    )

    aliases = preprocessor._collect_struct_type_aliases(
        code,
        set(structs_by_name),
        struct_spans,
        structs_by_name,
    )
    variables = preprocessor._collect_aliased_struct_variable_types(
        code,
        aliases,
        struct_spans,
    )

    assert aliases["value_t"][0].target == "Materialized_Value_with_tag"
    assert variables["value"][0][1] == "Materialized_Value_with_tag"


def test_preprocessor_collects_pointer_to_aliased_struct_parameter():
    code = """
    struct Params { int stride; };
    using params_t = Params;

    void use_params(const constant params_t* params) {
      int stride = params->stride;
    }
    """
    preprocessor = MetalPreprocessor()
    structs = preprocessor._find_concrete_struct_definitions(code)
    structs_by_name = {struct.name: struct for struct in structs}
    struct_spans = [struct.span for struct in structs]
    aliases = preprocessor._collect_struct_type_aliases(
        code,
        set(structs_by_name),
        struct_spans,
        structs_by_name,
    )

    variables = preprocessor._collect_aliased_struct_variable_types(
        code,
        aliases,
        struct_spans,
    )
    field_types = preprocessor._struct_field_types_at(
        variables,
        structs_by_name,
        code.index("params->stride"),
    )

    assert variables["params"][0][1] == "Params*"
    assert field_types == {"params->": {"stride": "int"}}


def test_preprocessor_deduces_template_bindings_from_materialization_provenance():
    preprocessor = MetalPreprocessor()
    preprocessor._materialized_struct_specializations["Holder_metal_half_t_true"] = (
        "Holder",
        ("metal::half_t", "true"),
    )
    bindings = {}

    preprocessor._infer_template_parameter_bindings_from_type(
        "Holder<T, Enabled>",
        "Holder_metal_half_t_true",
        {"T", "Enabled"},
        bindings,
    )

    assert bindings == {"T": "metal::half_t", "Enabled": "true"}

    plain_binding = {}
    preprocessor._infer_template_parameter_bindings_from_type(
        "T",
        "Holder_metal_half_t_true",
        {"T"},
        plain_binding,
    )

    assert plain_binding == {"T": "Holder_metal_half_t_true"}


def test_preprocessor_template_method_instantiations_are_deduplicated():
    # Two call sites with the same inferred argument type share ONE concrete
    # free function (deduplicated by struct/method/bindings).
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device const float* in [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        float a = op.reduce(in[i]);
        out[i] = op.reduce(a);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        output.count(
            "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        )
        == 1
    )
    assert "Sum__reduce__float(op, in[i])" in output
    assert "Sum__reduce__float(op, a)" in output


def test_preprocessor_template_method_uninferable_argument_clean_fails():
    # An un-inferable argument shape (a call of overloads whose results differ) raises a clean
    # MetalStructMethodError that PROPAGATES out of preprocess rather than
    # leaving a dangling `op.reduce(...)` / broken output.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };
    float helper(uint i){ return 1.0; }
    int helper(float i){ return 1; }

    kernel void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        out[i] = op.reduce(helper(i));
    }
    """
    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)
    assert excinfo.value.struct_name == "Sum"
    assert excinfo.value.method_name == "reduce"
    assert (
        excinfo.value.project_diagnostic_code == "project.translate.metal-struct-method"
    )


def test_preprocessor_template_method_takes_the_result_of_a_source_function():
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };
    struct Log { template <typename T> T operator()(T value) thread { return value; } };
    float helper(uint i){ return 1.0; }

    kernel void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        out[i] = op.reduce(helper(i)) + Log{}(helper(i));
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Sum__reduce__float(op, helper(i)) + " in output
    assert "Log__operator_call__float__temporary(helper(i))" in output
    assert "template" not in output


def test_preprocessor_skips_unreachable_uninferable_template_method_call():
    code = """
    struct Log {
      template <typename T> T operator()(T value) thread { return value; }
    };

    float opaque(float value) { return value; }

    float unused(float value) {
      return Log{}(opaque(value));
    }

    kernel void selected(device float* out [[buffer(0)]]) {
      out[0] = 1.0;
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "kernel void selected" in output
    assert "Log{}(opaque(value))" in output

    repeated_output = MetalPreprocessor()._lower_struct_member_functions(output)
    assert "kernel void selected" in repeated_output
    assert "Log{}(opaque(value))" in repeated_output


def test_preprocessor_reachable_uninferable_template_method_call_clean_fails():
    code = """
    struct Log {
      template <typename T> T operator()(T value) thread { return value; }
    };

    float opaque(float value) { return value; }
    int opaque(int value) { return value; }

    kernel void selected(device float* out [[buffer(0)]]) {
      out[0] = Log{}(opaque(1.0));
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.struct_name == "Log"
    assert error.method_name == "operator()"
    assert error.requested_signature == "Log(opaque(1.0))"


def test_preprocessor_addressed_element_side_effect_clean_fails_structured():
    code = """
    struct Fragment {
      template <typename SrcPtrType>
      static float load(SrcPtrType src) { return float(src[0]); }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]],
        uint index [[thread_position_in_grid]]) {
      out[index] = Fragment::load(&(src[index++]));
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.struct_name == "Fragment"
    assert error.method_name == "load"
    assert error.requested_signature == "Fragment.load(&(src[index++]))"
    assert error.suggested_action
    assert error.source_location["length"] == len("load(&(src[index++]))")
    assert "could not be inferred conservatively" in str(error)


@pytest.mark.parametrize("argument", ["src", "src + offset"])
def test_preprocessor_generic_pointer_without_address_space_clean_fails(argument):
    code = f"""
    struct Loader {{
      template <typename Pointer>
      float load(Pointer src) {{ return src[0]; }}
    }};

    void invoke(float* src, int offset) {{
      Loader loader;
      float value = loader.load({argument});
    }}
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.struct_name == "Loader"
    assert error.method_name == "load"
    assert error.requested_signature == f"loader.load({argument})"
    assert "could not be inferred conservatively" in str(error)


@pytest.mark.parametrize(
    "cast_expression",
    [
        "static_cast<float*>(src)",
        "static_cast<const float*>(src)",
        "static_cast<device half**>(src)",
        "static_cast<device thread half*>(src)",
        "static_cast<device device half*>(src)",
    ],
)
def test_preprocessor_generic_pointer_cast_without_single_address_space_clean_fails(
    cast_expression,
):
    code = f"""
    struct Loader {{
      template <typename Pointer>
      float load(Pointer src) {{ return float(src[0]); }}
    }};

    void invoke(const device half* src) {{
      Loader loader;
      float value = loader.load({cast_expression});
    }}
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.requested_signature == f"loader.load({cast_expression})"
    assert "could not be inferred conservatively" in str(error)


def test_preprocessor_unqualified_auto_pointer_clean_fails():
    code = """
    struct Loader {
      template <typename Pointer>
      float load(Pointer src) { return float(src[0]); }
    };

    void invoke(const device half* src) {
      Loader loader;
      auto pointer = static_cast<half*>(src);
      float value = loader.load(pointer);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.requested_signature == "loader.load(pointer)"
    assert "could not be inferred conservatively" in str(error)


def test_preprocessor_declared_unqualified_pointer_parameter_clean_fails():
    code = """
    struct Loader {
      template <typename U>
      float load(U* src) { return float(src[0]); }
    };

    kernel void k(
        const device half* src [[buffer(0)]],
        device float* out [[buffer(1)]]) {
      Loader loader;
      out[0] = loader.load(src);
    }
    """

    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)

    error = excinfo.value
    assert error.project_diagnostic_code == "project.translate.metal-struct-method"
    assert error.missing_capabilities == ("struct.template-method",)
    assert error.requested_signature == "loader.load(src)"
    assert "did not bind consistently" in str(error)


def test_preprocessor_template_method_conflicting_binding_clean_fails():
    # The single template parameter T appears in two parameters whose call-site
    # arguments infer to DIFFERENT concrete types (float and int). Rather than
    # silently keeping the first guess, this clean-fails (never guess).
    code = """
    struct D { template <typename T> T pick(T a, T b){ return a; } };

    kernel void k(
        device float* o [[buffer(0)]],
        device int* q [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        D d;
        o[i] = d.pick(o[i], q[i]);
    }
    """
    with pytest.raises(MetalStructMethodError):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_template_method_consistent_multi_param_instantiates():
    # A multi-parameter template method whose parameters consistently bind T to
    # one type instantiates to a single concrete free function.
    code = """
    struct D { template <typename T> T pick(T a, T b){ return a; } };

    kernel void k(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        D d;
        o[i] = d.pick(o[i], o[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float D__pick__float(thread D& self [[maybe_unused]], float a, float b)"
        in output
    )
    assert "D__pick__float(d, o[i], o[i])" in output


def test_preprocessor_template_method_unbound_parameter_clean_fails():
    # A template parameter that cannot be deduced from any argument (here T only
    # appears in the return type) clean-fails rather than guessing.
    code = """
    struct Maker { template <typename T> T make(float a){ return T(a); } };

    kernel void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Maker m;
        out[i] = m.make(out[i]);
    }
    """
    with pytest.raises(MetalStructMethodError):
        MetalPreprocessor().preprocess(code)


def test_preprocessor_template_method_lowering_is_noop_without_template_calls():
    # Regression-safety: a struct that DECLARES a template method but never CALLS
    # it is left untouched (the uninstantiated template would be dropped by the
    # parser exactly as before; no clean-fail, no spurious free function).
    code = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct Sum { float x; template <typename T> T reduce(T v){ return v; } };\n"
        "kernel void k(device float* o [[buffer(0)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "    o[i] = o[i] * 2.0;\n"
        "}\n"
    )
    output = MetalPreprocessor().preprocess(code)
    # No instantiation emitted and no exception raised; the data member survives.
    assert "Sum__reduce" not in output
    assert "float x;" in output


def test_preprocessor_template_method_full_pipeline_to_hlsl():
    # End-to-end: the Sum reduction example translates to valid HLSL with the
    # correct T=float instantiation (simd_sum -> WaveActiveSum) and no dangling
    # simd_reduce call.
    from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
    from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
    from crosstl.translator.lexer import Lexer as CrossGLLexer
    from crosstl.translator.parser import Parser as CrossGLParser

    code = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "template <typename U> struct Sum {"
        " template <typename T> T simd_reduce(T val){ return simd_sum(val); }"
        " U operator()(U a, U b){ return a + b; } };\n"
        "kernel void reduce(device const float* in [[buffer(0)]],"
        " device float* out [[buffer(1)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "    Sum<float> op;\n"
        "    float v = op.simd_reduce(in[i]);\n"
        "    out[i] = op(v, 0.0);\n"
        "}\n"
    )
    pre = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum_float__simd_reduce__float(thread Sum_float& self [[maybe_unused]], float val)"
        in pre
    )
    tokens = MetalLexer(pre).tokenize()
    ast = MetalParser(tokens).parse()
    crossgl = MetalToCrossGLConverter(threadgroup_size=32).generate(ast)
    parsed = CrossGLParser(CrossGLLexer(crossgl).get_tokens()).parse()
    hlsl = HLSLCodeGen().generate(parsed)
    # No dangling receiver call and no bare Metal `simd_reduce(` builtin survive
    # (the lowered free-function NAME legitimately contains the substring).
    assert "op.simd_reduce(" not in hlsl
    assert " simd_reduce(" not in hlsl
    assert "WaveActiveSum" in hlsl
    assert "Sum_float__simd_reduce__float(op, in_[i])" in hlsl


def test_preprocessor_instantiates_template_method_from_local_array_subscript():
    # A CALLED template member method whose argument is a LOCAL ARRAY subscript
    # (`totals[i]`, `T totals[N]`) instantiates with T = the array element type.
    # This is the dominant argument shape in MLX reduce, where reduction
    # accumulators are stack arrays.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device float* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        float totals[4];
        totals[i] = out[i];
        out[i] = op.reduce(totals[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        in output
    )
    assert "Sum__reduce__float(op, totals[i])" in output


def test_preprocessor_resolves_visible_aggregate_alias_for_local_array_subscript():
    # A concrete operator overload that competes with a template fallback must
    # type every argument exactly. The local stack array uses an alias whose
    # unique visible target is a retained aggregate, matching MLX complex
    # Max/Min reductions without treating arbitrary unknown aliases as types.
    code = """
    struct complex_t_float { float real; float imag; };
    using complex64_t = complex_t_float;

    struct Max_complex64_t {
        template <typename T>
        T operator()(T a, T b) thread { return a; }

        complex64_t operator()(complex64_t a, complex64_t b) thread {
            return a;
        }
    };

    kernel void k(
        device complex64_t* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Max_complex64_t op;
        complex64_t totals[4];
        totals[i] = op(out[i], totals[i]);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "Max_complex64_t__operator_call(op, out[i], totals[i])" in output
    assert "could not be inferred conservatively" not in output


def test_preprocessor_instantiates_template_method_from_threadgroup_array_subscript():
    # A `threadgroup U sh[N]` array local subscript is element-typed too.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device half* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        threadgroup half shared_vals[32];
        out[i] = op.reduce(shared_vals[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "half Sum__reduce__half(thread Sum& self [[maybe_unused]], half val)" in output
    )
    assert "Sum__reduce__half(op, shared_vals[i])" in output


def test_preprocessor_instantiates_template_method_from_member_access_subscript():
    # A member-access subscript `obj.member[i]` is element-typed via the struct
    # field's element type, even when the carrier struct (`Buf`) has NO methods.
    code = """
    struct Buf { device float* data; };
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        Buf init;
        o[i] = op.reduce(init.data[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        in output
    )
    assert "Sum__reduce__float(op, init.data[i])" in output


def test_preprocessor_instantiates_template_method_from_stdint_array_subscript():
    # C stdint scalar aliases (`int32_t`, `uint8_t`, ...) are recognized element
    # types, so an `int32_t values[N]` array subscript binds a called template
    # member method's parameter to int32_t. This is the shape that blocked MLX
    # scan (`op.simd_exclusive_scan(values[i])` on `int32_t values[N]`).
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device int* out [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        int32_t values[4];
        values[i] = out[i];
        out[i] = op.reduce(values[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "int32_t Sum__reduce__int32_t(thread Sum& self [[maybe_unused]], int32_t val)"
        in output
    )
    assert "Sum__reduce__int32_t(op, values[i])" in output


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "comment",
    ["// output", "// punctuation: , < > ( ) [ ] { }", '// "unterminated'],
)
def test_parameter_split_continues_after_line_comments(newline, comment):
    text = f"first, {comment}{newline}second, third"
    assert MetalPreprocessor()._split_top_level_commas(text) == [
        "first",
        f"{comment}{newline}second",
        "third",
    ]


@pytest.mark.parametrize(
    "text,expected",
    [
        (
            "first, second // trailing, comment",
            ["first", "second // trailing, comment"],
        ),
        ('"// ,", last', ['"// ,"', "last"]),
        ('"/* , */", last', ['"/* , */"', "last"]),
        ("'/', last", ["'/'", "last"]),
        ("call(first, // ) ,\nsecond), last", ["call(first, // ) ,\nsecond)", "last"]),
        ("Box<int, // > ,\nfloat>, last", ["Box<int, // > ,\nfloat>", "last"]),
        ("value /* , */ , last", ["value /* , */", "last"]),
    ],
)
def test_parameter_split_preserves_nested_comments_and_literals(text, expected):
    assert MetalPreprocessor()._split_top_level_commas(text) == expected


@pytest.mark.parametrize(
    "arguments",
    [
        ["1 << 5", "(32 >> 1)", "128"],
        ["(1 << 5)", "(1 << 4)", "128"],
        ["Box<(1 << 2), Pair<int, uint>>", "Tail<float>"],
        ["invoke(Box<int, uint>(), x < y)", "next"],
        ["data[(x < y) ? 0 : 1]", "last"],
        ["Thing{1 < 2, 3}", "last"],
        ['"text << , >"', "end"],
        ["1 << /* <, > */ 5", "16", "128"],
    ],
)
def test_template_delimiters_preserve_expression_operators(arguments):
    preprocessor = MetalPreprocessor()
    text = ", ".join(arguments)
    assert preprocessor._split_top_level_commas(text) == arguments
    template = f"Outer<{text}>"
    assert preprocessor._find_matching_angle(template + " trailing", 5) == (
        len(template) - 1
    )


def test_constrained_call_infers_parameters_after_line_comments():
    source = """
    template <typename T, enable_if_t<is_same_v<T, uint>, bool> = true>
    T identity(T value) { return value; }
    kernel void copy_index(
        device uint* out [[buffer(0)]], // output, [B, T]
        constant uint& count [[buffer(1)]], // number of elements
        uint tid [[thread_position_in_grid]]) {
        out[tid] = identity(tid) + count;
    }
    """
    output = MetalPreprocessor().preprocess(source)
    assert "uint identity_uint(uint value)" in output
    assert "identity_uint(tid) + count" in output


def test_infer_argument_type_recognizes_stdint_scalar_aliases():
    # stdint scalar aliases infer as themselves across the subscript / cast /
    # bare-local shapes (they carry known sizes for SFINAE `sizeof(T)`).
    pp = MetalPreprocessor()
    assert pp._infer_argument_type("vals[i]", {"vals": "int32_t"}, {}) == "int32_t"
    assert pp._infer_argument_type("uint8_t(x)", {}, {}) == "uint8_t"
    assert pp._infer_argument_type("v", {}, {"v": "int64_t"}) == "int64_t"


@pytest.mark.parametrize("operator", ["+", "-", "*", "/", "%"])
@pytest.mark.parametrize(
    "left,right,expected",
    [
        ("bool", "bool", "int"),
        ("char", "char", "int"),
        ("uchar", "short", "int"),
        ("ushort", "ushort", "int"),
        ("int", "uint", "uint"),
        ("uint", "int", "uint"),
        ("int32_t", "uint32_t", "uint"),
        ("uint32_t", "int64_t", "long"),
        ("long", "uint", "long"),
        ("long", "ulong", "ulong"),
        ("size_t", "int", "ulong"),
        ("uint64_t", "long", "ulong"),
        ("short2", "short2", "short2"),
        ("uint3", "uint3", "uint3"),
        ("int4", "int4", "int4"),
    ],
)
def test_integral_arithmetic_inference_preserves_result_type(
    operator, left, right, expected
):
    assert (
        MetalPreprocessor()._infer_argument_type(
            f"left {operator} right", {}, {"left": left, "right": right}
        )
        == expected
    )


@pytest.mark.parametrize(
    "left,right",
    [
        ("float", "float"),
        ("float", "int"),
        ("half", "uint"),
        ("Value", "int"),
        ("Value", "Value"),
        ("device int*", "int"),
        ("uint2", "int2"),
        ("uint2", "uint3"),
        ("bool2", "bool2"),
    ],
)
def test_remainder_inference_rejects_unproven_operators(left, right):
    assert (
        MetalPreprocessor()._infer_argument_type(
            "left % right", {}, {"left": left, "right": right}
        )
        is None
    )


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("n % 24", "uint"),
        ("(n % 24) * 2", "uint"),
        ("n / 24 % 3", "uint"),
        ("n % (3 * 2)", "uint"),
        ("n %= 24", None),
        ("n % 1.0f", None),
    ],
)
def test_remainder_inference_preserves_grouping(expression, expected):
    assert (
        MetalPreprocessor()._infer_argument_type(expression, {}, {"n": "uint"})
        == expected
    )


def test_infer_argument_type_recognizes_pointer_arguments_and_offsets():
    pp = MetalPreprocessor()
    buffers = {
        "input": "half",
        "output": "float",
        "same_type_input": "half",
        "other": "int",
    }
    locals_ = {"offset": "int", "wide_offset": "uint64_t"}

    assert pp._infer_argument_type("output", buffers, locals_) == "float"
    assert pp._infer_argument_type("input + offset", buffers, locals_) == "half"
    assert pp._infer_argument_type("wide_offset + input", buffers, locals_) == "half"
    assert pp._infer_argument_type("input - offset", buffers, locals_) == "half"
    assert pp._infer_argument_type("input + offset + 1", buffers, locals_) == "half"
    promoted_locals = {"lane": "short", "stride": "int", "index": "int"}
    assert pp._infer_argument_type("lane * stride", {}, promoted_locals) == "int"
    assert (
        pp._infer_argument_type(
            "input + lane * stride + index", buffers, promoted_locals
        )
        == "half"
    )
    # A scalar converts to the vector's element type: short2 * int is short2.
    assert (
        pp._infer_argument_type(
            "lane2 * stride", {}, {"lane2": "short2", "stride": "int"}
        )
        == "short2"
    )
    assert pp._infer_argument_type("input + other", buffers, locals_) is None
    assert pp._infer_argument_type("input - same_type_input", buffers, locals_) is None
    assert pp._infer_argument_type("2 - input", buffers, locals_) is None
    assert pp._infer_argument_type("input + 1.0", buffers, locals_) is None
    assert pp._infer_argument_type("input * 2", buffers, locals_) is None
    assert pp._infer_argument_type("input / 2", buffers, locals_) is None
    assert pp._infer_argument_type("input * offset", buffers, locals_) is None


def test_infer_argument_type_preserves_addressed_element_pointer_type():
    pp = MetalPreprocessor()
    code = """
    kernel void k(const device half* src [[buffer(0)]]) {
      threadgroup float scratch[64];
    }
    """
    positioned = pp._collect_buffer_element_types(code, [])
    buffers = pp._flatten_types_at(positioned, len(code))

    assert (
        pp._infer_argument_type(
            "&(src[(i * 8) * 36 + (j * 8)])",
            buffers,
            {"i": "short", "j": "short"},
        )
        == "const device half*"
    )
    assert (
        pp._infer_argument_type("&scratch[i + 1]", buffers, {"i": "ushort"})
        == "threadgroup float*"
    )


def test_infer_argument_type_preserves_qualified_pointer_expressions():
    pp = MetalPreprocessor()
    code = "kernel void k(const device half* src [[buffer(0)]]) {}"
    positioned = pp._collect_buffer_element_types(code, [])
    buffers = pp._flatten_types_at(positioned, len(code))
    locals_ = {"offset": "uint"}

    assert pp._infer_argument_type("src", buffers, locals_) == "const device half*"
    assert (
        pp._infer_argument_type("src + offset", buffers, locals_)
        == "const device half*"
    )
    assert (
        pp._infer_argument_type("offset + src", buffers, locals_)
        == "const device half*"
    )
    assert (
        pp._infer_argument_type("src - offset", buffers, locals_)
        == "const device half*"
    )
    assert pp._infer_argument_type("offset - src", buffers, locals_) is None


def test_infer_argument_type_dereferences_only_proven_pointer_shapes():
    pp = MetalPreprocessor()
    code = "kernel void k(const device half* row [[buffer(0)]]) {}"
    positioned = pp._collect_buffer_element_types(code, [])
    buffers = pp._flatten_types_at(positioned, len(code))
    locals_ = {
        "index": "uint",
        "local": "threadgroup float*",
        "aggregate_ref": "thread complex_t_float&",
        "pointer_ref": "const device half*&",
    }

    assert pp._infer_argument_type("*row", buffers, locals_) == "half"
    assert pp._infer_argument_type("*row++", buffers, locals_) == "half"
    assert pp._infer_argument_type("*(row--)", buffers, locals_) == "half"
    assert pp._infer_argument_type("*(row + index)", buffers, locals_) == "half"
    assert pp._infer_argument_type("*local++", buffers, locals_) == "float"
    assert (
        pp._infer_argument_type("aggregate_ref", buffers, locals_) == "complex_t_float"
    )
    assert (
        pp._infer_argument_type("pointer_ref", buffers, locals_) == "const device half*"
    )

    for unsupported in (
        "*missing++",
        "*next(row)",
        "*++row",
        "**row",
        "*(row + 1.0)",
        "*(row, row)",
    ):
        assert pp._infer_argument_type(unsupported, buffers, locals_) is None


_POSTINCREMENT_CONSTRAINED_FUNCTOR_SOURCE = """
#include <metal_stdlib>
using namespace metal;

template <typename U>
struct Max {
  template <typename T>
  metal::enable_if_t<metal::is_integral_v<T>, T> operator()(T a, T b) thread {
    return a > b ? a : b;
  }

  template <typename T>
  metal::enable_if_t<!metal::is_integral_v<T>, T> operator()(T a, T b) thread {
    return a > b ? a : b;
  }
};

kernel void reduce(
    const device float* row [[buffer(0)]],
    device float* out [[buffer(1)]]) {
  Max<float> op;
  float total = row[0];
  total = op(*row++, total);
  out[0] = total;
}
"""


def test_preprocessor_lowers_constrained_functor_from_postincremented_pointer():
    output = MetalPreprocessor().preprocess(_POSTINCREMENT_CONSTRAINED_FUNCTOR_SOURCE)

    assert (
        "float Max_float__operator_call__float("
        "thread Max_float& self [[maybe_unused]], float a, float b)" in output
    )
    assert "Max_float__operator_call__float(op, *row++, total)" in output
    assert output.count("row++") == 1
    assert "op(*row" not in output

    # The lowered source must also survive the native-source parser; this catches
    # a rewrite that happens to look plausible as text but leaves an invalid AST.
    MetalParser(MetalLexer(output).tokenize()).parse()


_COMPLEX_REFERENCE_CONSTRAINED_FUNCTOR_SOURCE = """
#include <metal_stdlib>
using namespace metal;

struct complex_t_float { float real; float imag; };
using complex64_t = complex_t_float;

struct Max {
  template <typename T>
  metal::enable_if_t<metal::is_integral_v<T>, T> operator()(T a, T b) thread {
    return a;
  }

  template <typename T>
  metal::enable_if_t<!metal::is_integral_v<T>, T> operator()(T a, T b) thread {
    return a;
  }

  complex64_t operator()(complex64_t a, complex64_t b) thread {
    return a;
  }
};

void reduce_one(
    thread complex_t_float& total,
    const device complex64_t* row) {
  Max op;
  total = op(*row++, total);
}

kernel void reduce_complex(
    const device complex64_t* row [[buffer(0)]],
    device complex64_t* out [[buffer(1)]]) {
  complex_t_float total = row[0];
  reduce_one(total, row);
  out[0] = total;
}
"""


def test_preprocessor_prefers_exact_complex_overload_for_reference_argument():
    output = MetalPreprocessor().preprocess(
        _COMPLEX_REFERENCE_CONSTRAINED_FUNCTOR_SOURCE
    )

    assert "Max__operator_call(op, *row++, total)" in output
    assert "Max__operator_call__complex" not in output
    assert output.count("row++") == 1
    assert "op(*row" not in output
    MetalParser(MetalLexer(output).tokenize()).parse()


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("static_cast<const device half*>(src)", "const device half*"),
        (
            "static_cast<threadgroup volatile float*>(src)",
            "threadgroup volatile float*",
        ),
        ("static_cast<float*>(src)", None),
        ("static_cast<const float*>(src)", None),
        ("static_cast<device float**>(src)", None),
        ("static_cast<device thread float*>(src)", None),
        ("static_cast<device device float*>(src)", None),
    ],
)
def test_infer_argument_type_validates_pointer_static_cast_target(expression, expected):
    assert MetalPreprocessor()._infer_argument_type(expression, {}, {}) == expected


@pytest.mark.parametrize(
    ("local_type", "expected"),
    [
        ("const threadgroup half*", "const threadgroup half*"),
        ("half*", None),
        ("threadgroup half**", None),
        ("device thread half*", None),
    ],
)
def test_infer_argument_type_validates_propagated_local_pointer_type(
    local_type, expected
):
    pp = MetalPreprocessor()
    assert pp._infer_argument_type("pointer", {}, {"pointer": local_type}) == expected
    offset_expected = expected if expected is not None else None
    assert (
        pp._infer_argument_type(
            "pointer + offset", {}, {"pointer": local_type, "offset": "uint"}
        )
        == offset_expected
    )


def test_infer_argument_type_validates_cached_pointer_return_type():
    pp = MetalPreprocessor()
    pp._record_known_member_function_return_type(
        "Source__addressed", "const device half*"
    )
    pp._known_member_function_return_types["Source__unqualified"] = "half*"

    assert (
        pp._infer_argument_type("Source__addressed(src)", {}, {})
        == "const device half*"
    )
    assert pp._infer_argument_type("Source__unqualified(src)", {}, {}) is None


@pytest.mark.parametrize(
    "expression",
    [
        "&(src[index++])",
        "&(src[next(index)])",
        "&(src[index = 0])",
        "&(src[index, 0])",
        "&(src[index ? 1 : 0])",
        "&(src[index][0])",
        "&(src[index] + 1)",
        "&(missing[index])",
    ],
)
def test_infer_argument_type_rejects_unsupported_addressed_elements(expression):
    pp = MetalPreprocessor()
    code = "kernel void k(const device float* src [[buffer(0)]]) {}"
    positioned = pp._collect_buffer_element_types(code, [])
    buffers = pp._flatten_types_at(positioned, len(code))

    assert pp._infer_argument_type(expression, buffers, {"index": "uint"}) is None


def test_infer_argument_type_rejects_address_without_pointer_metadata():
    # An element-only legacy view cannot prove the source address space.
    assert (
        MetalPreprocessor()._infer_argument_type(
            "&(src[index])", {"src": "float"}, {"index": "uint"}
        )
        is None
    )


@pytest.mark.parametrize(
    "declaration, expected",
    [
        ("int value = 1;", "thread int*"),
        ("const uint value = 1u;", "thread const uint*"),
        ("threadgroup int value;", "threadgroup int*"),
    ],
)
def test_infer_argument_type_preserves_addressed_local_storage(declaration, expected):
    pp = MetalPreprocessor()
    code = f"kernel void k() {{ {declaration} use(&value); }}"
    declarations = pp._collect_local_variable_types(code, [])
    locals_ = pp._flatten_types_at(declarations, code.index("use(&value)"))
    assert pp._infer_argument_type("&(value)", {}, locals_) == expected
    assert (
        pp._infer_argument_type(
            "&value", {}, pp._flatten_types_at(declarations, len(code))
        )
        is None
    )
    assert pp._infer_argument_type("&value", {}, {"value": "int"}) is None
    global_types = pp._collect_local_variable_types(declaration, [])
    assert (
        pp._infer_argument_type(
            "&value", {}, pp._flatten_types_at(global_types, len(declaration))
        )
        is None
    )


def test_infer_argument_type_simd_group_builtin_returns_first_arg_type():
    # A SIMD/quad group built-in that moves/combines lane values returns the type
    # of its first argument, so scan's
    # `operator()(val, simd_shuffle_and_fill_up(val, init, i))` can be typed.
    pp = MetalPreprocessor()
    locals_ = {"val": "float", "x": "int32_t"}
    assert (
        pp._infer_argument_type("simd_shuffle_and_fill_up(val, init, i)", {}, locals_)
        == "float"
    )
    assert (
        pp._infer_argument_type("simd_prefix_inclusive_sum(x)", {}, locals_)
        == "int32_t"
    )
    assert pp._infer_argument_type("simd_sum(val)", {}, locals_) == "float"
    # An unrecognized function name is not inferred (never guesses).
    assert pp._infer_argument_type("some_helper(val)", {}, locals_) is None


def test_preprocessor_instantiates_template_method_from_member_access():
    # A bare member access `obj.member` (non-subscript) resolves to the field's
    # declared type.
    code = """
    struct Pt { float x; };
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        Pt p;
        o[i] = op.reduce(p.x);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        in output
    )
    assert "Sum__reduce__float(op, p.x)" in output


def test_preprocessor_instantiates_template_method_from_pointer_member_access():
    code = """
    struct Params { const int stride; device float* data; };
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        constant const Params* params [[buffer(0)]],
        device int* out [[buffer(1)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        out[i] = op.reduce(params->stride);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "int Sum__reduce__int(thread Sum& self [[maybe_unused]], int val)" in output
    assert "Sum__reduce__int(op, params->stride)" in output


def test_preprocessor_instantiates_template_method_from_union_local():
    # A union-typed local (`bool4_or_uint update;`) is recognized by the local
    # scanner, so a bare such local is an inferable call argument.
    code = """
    union bool4_or_uint { bool4 b; unsigned int i; };
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device uint* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        bool4_or_uint update;
        o[i] = op.reduce(update).i;
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "bool4_or_uint Sum__reduce__bool4_or_uint(thread Sum& self [[maybe_unused]], "
        "bool4_or_uint val)" in output
    )
    assert "Sum__reduce__bool4_or_uint(op, update)" in output


def test_preprocessor_instantiates_template_method_from_struct_local():
    # A struct-typed local of a method-less carrier is an inferable bare argument.
    code = """
    struct Pair { float a; float b; };
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    kernel void k(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        Sum op;
        Pair p;
        o[i] = op.reduce(p).a;
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "Pair Sum__reduce__Pair(thread Sum& self [[maybe_unused]], Pair val)" in output
    )
    assert "Sum__reduce__Pair(op, p)" in output


def test_preprocessor_instantiates_template_method_from_function_pointer_parameter():
    # A call argument that subscripts a POINTER PARAMETER of the enclosing
    # function (`device T* p` -> `p[i]` is T) is inferable.
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    float helper(device float* p, uint i) {
        Sum op;
        return op.reduce(p[i]);
    }

    kernel void k(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        o[i] = helper(o, i);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "float Sum__reduce__float(thread Sum& self [[maybe_unused]], float val)"
        in output
    )
    assert "Sum__reduce__float(op, p[i])" in output


def test_preprocessor_instantiates_template_method_from_function_scalar_parameter():
    # A call argument that is a bare SCALAR PARAMETER of the enclosing function is
    # inferable (the local-declaration scanner alone misses comma-terminated
    # parameters).
    code = """
    struct Sum { template <typename T> T reduce(T val){ return val; } };

    half helper(half v) {
        Sum op;
        return op.reduce(v);
    }

    kernel void k(
        device half* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        o[i] = helper(o[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert (
        "half Sum__reduce__half(thread Sum& self [[maybe_unused]], half val)" in output
    )
    assert "Sum__reduce__half(op, v)" in output


def test_preprocessor_template_member_lowering_is_deterministic_across_kernels():
    # Regression for a PYTHONHASHSEED-dependent ordering bug: two kernels in one
    # file that each declare a variable named `op` of a DIFFERENT concrete functor
    # type must resolve `op` per-kernel (nearest preceding declaration) instead of
    # collapsing to one set-iteration-order winner. The lowered output is the same
    # regardless of declaration discovery order.
    code = """
    struct SumF { template <typename T> T reduce(T val){ return val + val; } };
    struct MaxF { template <typename T> T reduce(T val){ return val; } };

    kernel void k_sum(
        device float* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        SumF op;
        float totals[4];
        o[i] = op.reduce(totals[i]);
    }

    kernel void k_max(
        device int* o [[buffer(0)]],
        uint i [[thread_position_in_grid]]) {
        MaxF op;
        int totals[4];
        o[i] = op.reduce(totals[i]);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    # Each kernel binds `op` to its OWN struct type and element type.
    assert (
        "float SumF__reduce__float(thread SumF& self [[maybe_unused]], float val)"
        in output
    )
    assert (
        "int MaxF__reduce__int(thread MaxF& self [[maybe_unused]], int val)" in output
    )
    assert "SumF__reduce__float(op, totals[i])" in output
    assert "MaxF__reduce__int(op, totals[i])" in output
    # No cross-kernel mis-binding.
    assert "MaxF__reduce__float" not in output
    assert "SumF__reduce__int" not in output


def test_infer_argument_type_local_array_and_member_subscript():
    # Direct unit coverage of the conservative inference contract for the new
    # shapes, using flat (position-resolved) views like the call site builds.
    pp = MetalPreprocessor()
    buffers = {"totals": "float", "buf": "uint"}
    locals_ = {"acc": "half", "update": "bool4_or_uint"}
    fields = {"init": {"data": "float[4]", "scale": "half"}}
    # Local array / buffer subscript -> element type.
    assert pp._infer_argument_type("totals[i]", buffers, locals_, fields) == "float"
    assert pp._infer_argument_type("buf[i + 1]", buffers, locals_, fields) == "uint"
    # Member-access subscript -> struct field element type.
    assert (
        pp._infer_argument_type("init.data[elem]", buffers, locals_, fields) == "float"
    )
    # Bare member access -> field type.
    assert pp._infer_argument_type("init.scale", buffers, locals_, fields) == "half"
    pointer_fields = {"params->": {"stride": "int", "data": "const device float*"}}
    assert (
        pp._infer_argument_type("params->stride", buffers, locals_, pointer_fields)
        == "int"
    )
    assert (
        pp._infer_argument_type("params->data[i]", buffers, locals_, pointer_fields)
        == "float"
    )
    assert (
        pp._infer_argument_type("params->data", buffers, locals_, pointer_fields)
        == "const device float*"
    )
    assert (
        pp._infer_argument_type("params.stride", buffers, locals_, pointer_fields)
        is None
    )
    assert pp._infer_argument_type("init->scale", buffers, locals_, fields) is None
    # Union / struct local -> its declared type.
    assert (
        pp._infer_argument_type("update", buffers, locals_, fields) == "bool4_or_uint"
    )
    # Unknown shapes stay un-inferable (never guess).
    assert pp._infer_argument_type("missing[i]", buffers, locals_, fields) is None
    assert pp._infer_argument_type("init.unknown", buffers, locals_, fields) is None
    assert pp._infer_argument_type("foo()", buffers, locals_, fields) is None


@pytest.mark.parametrize(
    "declaration, expression, expected",
    [
        ("float[2][3]", "data.values[1]", "float[3]"),
        ("float[2][3]", "data.values[1][2]", "float"),
        ("float[2][3]", "data.values[1][2][0]", None),
        ("array<int, 4>", "data.values[i++]", "int"),
        ("const metal::array<int, 4>", "data.values[i]", "int"),
        ("array<array<uint, 2>, 3>", "data.values[i][j]", "uint"),
        ("array<const device float*, 2>", "data.values[i]", "const device float*"),
        ("array<const device float*, 2>", "data.values[i][j]", "float"),
        ("const device float*[2]", "data.values[i]", "const device float*"),
        ("const device float*[2]", "data.values[i][j]", "float"),
        ("array<const constant int*, 2>", "data.values[i][j]", "int"),
        ("array<threadgroup uint*, 2>", "data.values[i]", "threadgroup uint*"),
        ("float", "data.values[i]", None),
        ("Other<int, 4>", "data.values[i]", None),
        ("array<int>", "data.values[i]", None),
        ("array<int, 4>", "data.values[]", None),
        ("array<int, 4>", "data.values[i]garbage[j]", None),
        ("array<int, 4>", "data.values[i][", None),
        ("array<int, 4>", "data->values[i]", None),
    ],
)
def test_infer_argument_type_preserves_member_array_layers(
    declaration, expression, expected
):
    assert (
        MetalPreprocessor()._infer_argument_type(
            expression, {}, {}, {"data": {"values": declaration}}
        )
        == expected
    )


@pytest.mark.parametrize("operator", ("++", "--"))
@pytest.mark.parametrize("kind", ("int", "uint", "short", "ulong", "float", "half"))
def test_infer_argument_type_scalar_postfix_updates(kind, operator):
    assert (
        MetalPreprocessor()._infer_argument_type(
            f"(value {operator})", {}, {"value": kind}
        )
        == kind
    )


@pytest.mark.parametrize(
    "kind", ("Counter", "uint2", "bool", "const int", "device int*", "")
)
def test_infer_argument_type_postfix_does_not_guess_overloads(kind):
    assert (
        MetalPreprocessor()._infer_argument_type("value++", {}, {"value": kind}) is None
    )


def test_inferred_postfix_retains_const_declaration_provenance():
    from crosstl.backend.Metal.preprocessing.support import _MetalAddressableValueType

    declared = _MetalAddressableValueType("uint", "const thread uint*")
    assert (
        MetalPreprocessor()._infer_argument_type("value++", {}, {"value": declared})
        is None
    )


def test_constrained_scalar_postfix_argument_retains_single_update():
    output = MetalPreprocessor().preprocess("""#include <metal_stdlib>
    using namespace metal;
    template<typename T, enable_if_t<is_integral_v<T>, bool> = true>
    T take(T value) { return value; }
    kernel void k(device uint* output [[buffer(0)]]) {
        uint index = 3u;
        output[0] = take(index++);
        output[1] = index;
    }
    """)
    assert "take_uint(index++)" in output
    assert output.count("index++") == 1


@pytest.mark.parametrize("qualifier", ("", "metal::"))
@pytest.mark.parametrize("kind", ("float", "uint", "float2", "half4"))
def test_infer_argument_type_builtin_bitcast_result(qualifier, kind):
    assert (
        MetalPreprocessor()._infer_argument_type(
            f"{qualifier}as_type<{kind}>(input[index++])", {}, {}
        )
        == kind
    )


@pytest.mark.parametrize(
    "expression",
    (
        "as_type<float>()",
        "as_type<float>(x, y)",
        "as_type<Unknown>(x)",
        "as_type<float>(x) + 1",
        "other::as_type<float>(x)",
    ),
)
def test_infer_argument_type_bitcast_requires_exact_builtin_call(expression):
    assert MetalPreprocessor()._infer_argument_type(expression, {}, {}) is None


@pytest.mark.parametrize(
    "declaration",
    (
        "template<typename T> uint as_type(uint value) { return value; }",
        "template<typename T> uint as_type(uint value);",
        "uint as_type(uint value);",
        "namespace custom { template<typename T> uint as_type(uint value); }",
    ),
)
def test_inferred_bitcast_respects_source_declarations_and_reuse(declaration):
    pp = MetalPreprocessor()
    pp._configure_inferred_bitcast_ownership(declaration)
    assert (
        pp._infer_argument_type("as_type<float>(value)", {}, {"value": "uint"}) is None
    )
    pp._configure_inferred_bitcast_ownership("kernel void k() {}")
    assert (
        pp._infer_argument_type("as_type<float>(value)", {}, {"value": "uint"})
        == "float"
    )
    assert (
        pp._infer_argument_type("as_type<float>(value)", {}, {"as_type": "Custom"})
        is None
    )


@pytest.mark.parametrize("sign", ("+", "-"))
@pytest.mark.parametrize(
    "literal,kind",
    (
        ("1.5f", "float"),
        ("1e-2", "float"),
        ("2.5h", "half"),
        ("3", "int"),
        ("0x4", "int"),
        ("5u", "uint"),
    ),
)
def test_infer_argument_type_signed_numeric_literal(sign, literal, kind):
    assert (
        MetalPreprocessor()._infer_argument_type(f"({sign} {literal})", {}, {}) == kind
    )


@pytest.mark.parametrize(
    "expression",
    (
        "-Custom{}",
        "+value",
        "--1",
        "++2",
        "-1.0f; extra",
    ),
)
def test_infer_argument_type_signed_literal_does_not_guess_operators(expression):
    assert (
        MetalPreprocessor()._infer_argument_type(expression, {}, {"value": "Custom"})
        is None
    )


@pytest.mark.parametrize(
    "expression,expected",
    (
        # Unary minus promotes a bool operand to int ([expr.unary.op]/8, [conv.prom]/6).
        ("-true", "int"),
        ("-as_type<float>(bits)", "float"),
    ),
)
def test_infer_argument_type_built_in_unary_sign_of_typed_operand(expression, expected):
    assert (
        MetalPreprocessor()._infer_argument_type(expression, {}, {"value": "Custom"})
        == expected
    )


def test_constrained_signed_literal_retains_operand_and_specialization():
    output = MetalPreprocessor().preprocess("""#include <metal_stdlib>
    using namespace metal;
    template<typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
    T take(T value) { return value; }
    kernel void k(device float* output [[buffer(0)]]) {
        output[0] = take(-1.5f);
    }
    """)
    assert "take_float(-1.5f)" in output


def test_infer_argument_type_builtin_vector_swizzle():
    pp = MetalPreprocessor()
    locals_ = {"dims": "short2", "color": "const float4"}

    assert pp._infer_argument_type("dims.y", {}, locals_) == "short"
    assert pp._infer_argument_type("color.rgb", {}, locals_) == "float3"
    assert pp._infer_argument_type("dims.z", {}, locals_) is None
    assert pp._infer_argument_type("dims.xr", {}, locals_) is None
    assert pp._infer_argument_type("dims->y", {}, locals_) is None


def test_preprocessor_instantiates_template_method_from_vector_component_parameter():
    code = """
    struct BaseFrag {
      template <typename LimX, typename LimY>
      static void load_safe(LimX lim_x, LimY lim_y) {}
    };

    struct Tile {
      using Frag = BaseFrag;

      template <typename U>
      void load_safe(const device U* src, const short2 dims) {
        Frag::load_safe(dims.y, dims.x);
      }
    };

    kernel void k(
        const device float* src [[buffer(0)]],
        short2 dims [[thread_position_in_grid]]) {
      Tile tile;
      tile.load_safe(src, dims);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "void BaseFrag__load_safe__short_short(short lim_x, short lim_y)" in output
    assert "BaseFrag__load_safe__short_short(dims.y, dims.x)" in output


def test_const_for_loop_parameter_substitution_ignores_member_identifiers():
    output = MetalPreprocessor()._substitute_const_for_loop_parameter(
        "state.idx = idx.value; ptr->idx = Type::idx;", "idx", 3
    )

    assert output == "state.idx = 3; ptr->idx = Type::idx;"


def test_infer_argument_type_arithmetic_construction_and_functor_call():
    # Direct coverage of the arithmetic / construction / functor-call inference
    # rules, using struct metadata parsed from a small snippet exactly as the
    # call site builds it. These are the shapes MLX's complex unary ops feed to
    # template member methods (e.g. `x + i * Sqrt{}(1.0 - x * x)`).
    pp = MetalPreprocessor()
    snippet = """
    struct complex64_t { float real; float imag; };
    struct Sqrt {
        template <typename T> T operator()(T x) { return x; }
        complex64_t operator()(complex64_t x) { return {x.real, x.imag}; }
    };
    struct Square {
        template <typename T> T operator()(T x) { return x * x; }
    };
    struct Real {
        float operator()(complex64_t x) { return x.real; }
    };
    """
    structs = {
        struct.name: struct for struct in pp._find_concrete_struct_definitions(snippet)
    }
    buffers = {"buf": "complex64_t"}
    locals_ = {"x": "complex64_t", "i": "complex64_t", "f": "float", "n": "int"}

    def infer(expr):
        return pp._infer_argument_type(expr, buffers, locals_, {}, structs)

    # Binary arithmetic between identical operand types keeps that type.
    assert infer("x + i") == "complex64_t"
    assert infer("x * i - x") == "complex64_t"
    assert infer("n + n") == "int"
    # An AGGREGATE concrete operand absorbs a numeric literal (its arithmetic
    # operators return the aggregate).
    assert infer("1.0 - x * x") == "complex64_t"
    assert infer("x / 2.0") == "complex64_t"
    assert infer("buf[i] + 1.0") == "complex64_t"
    # A scalar keeps its type when the literal does not out-rank it.
    assert infer("f + 1") == "float"
    # ...but a floating literal converts an INTEGER scalar: an unsuffixed
    # literal is float in Metal, so `int + 1.0` is float, not int.
    assert infer("n + 1.0") == "float"
    # Two DIFFERENT concrete non-literal types are ambiguous -> never guess.
    assert infer("x + f") is None
    # Brace construction of a recognized type.
    assert infer("complex64_t{0.0, 1.0}") == "complex64_t"
    assert infer("IndexTag<1>{}") == "IndexTag<1>"
    # Functor construction-and-call: concrete overload match, template identity,
    # and an argument-independent (fixed) return type.
    assert infer("Sqrt{}(x)") == "complex64_t"
    assert infer("Sqrt{}(1.0 - x * x)") == "complex64_t"
    assert infer("Square{}(f)") == "float"
    assert infer("Real{}(x)") == "float"
    # The full composed argument from MLX's complex arccos infers conservatively.
    assert infer("x + i * Sqrt{}(1.0 - x * x)") == "complex64_t"
    # Still never guesses for un-inferable shapes (missing struct / operand).
    assert infer("Mystery{}(x)") is None
    assert infer("x + mystery") is None
    # Without struct metadata, construction / functor-call shapes stay un-inferable.
    assert (
        pp._infer_argument_type("complex64_t{0.0, 1.0}", buffers, locals_, {}) is None
    )
    assert pp._infer_argument_type("Sqrt{}(x)", buffers, locals_, {}) is None


def test_collect_buffer_element_types_rejects_non_declaration_subscripts():
    # The array-declaration scanner must NEVER record a bogus element type from a
    # statement that merely matches the `<token> name[` shape — e.g.
    # `return totals[i]` (leading token `return`) or a control-flow subscript.
    # Only a recognized scalar/vector or struct/union element type is accepted.
    pp = MetalPreprocessor()
    code = (
        "struct Pair { float a; };\n"
        "kernel void k(device float* o [[buffer(0)]],"
        " uint i [[thread_position_in_grid]]) {\n"
        "    float totals[4];\n"
        "    Pair items[4];\n"
        "    return totals[i];\n"
        "    if (i) block[i];\n"
        "}\n"
    )
    element_types = pp._collect_buffer_element_types(code, [])
    # totals is a real `float totals[4]` array; the only recorded type is float.
    assert [t.element_type for _, t in element_types.get("totals", [])] == ["float"]
    assert [t.pointer_type for _, t in element_types.get("totals", [])] == [
        "thread float*"
    ]
    # A struct array records its element struct type.
    assert [t.element_type for _, t in element_types.get("items", [])] == ["Pair"]
    assert [t.pointer_type for _, t in element_types.get("items", [])] == [
        "thread Pair*"
    ]
    # `return`/`if` tokens never become element types.
    assert "block" not in element_types
    assert all(
        t.element_type not in {"return", "if", "else", "for", "while"}
        for entries in element_types.values()
        for _, t in entries
    )


def test_collect_buffer_element_types_preserves_leading_const_pointer_qualifiers():
    pp = MetalPreprocessor()
    code = """
    void read(
        const device half* device_src,
        const threadgroup float* group_src) {}
    """

    element_types = pp._collect_buffer_element_types(code, [])

    assert [entry.pointer_type for _, entry in element_types.get("device_src", [])] == [
        "const device half*"
    ]
    assert [entry.pointer_type for _, entry in element_types.get("group_src", [])] == [
        "const threadgroup float*"
    ]


# --------------------------------------------------------------------------- #
# SFINAE-overloaded template member methods (MLX `simd_reduce`, issue #1354).  #
# --------------------------------------------------------------------------- #

# A synthetic struct mirroring MLX's DEFINE_SIMD_REDUCE() macro expansion plus a
# return-type-SFINAE `simd_reduce_impl` (Min/Max style), used across the tests
# below. It exercises BOTH SFINAE layers: the non-type constraint on
# `simd_reduce` (sizeof) and the return-type constraint on `simd_reduce_impl`
# (is_integral_v).
_SFINAE_SIMD_REDUCE_STRUCT = (
    "static constant constexpr const uint8_t simd_size = 32;\n"
    "template <typename U>\n"
    "struct Red {\n"
    "  template <typename T, metal::enable_if_t<sizeof(T) < 8, bool> = true>\n"
    "  T simd_reduce(T val) { return simd_reduce_impl(val); }\n"
    "  template <typename T, metal::enable_if_t<sizeof(T) == 8, bool> = true>\n"
    "  T simd_reduce(T val) {\n"
    "    for (short i = simd_size / 2; i > 0; i /= 2) {\n"
    "      val = operator()(val, simd_shuffle_down(val, i));\n"
    "    }\n"
    "    return val;\n"
    "  }\n"
    "  template <typename T>\n"
    "  metal::enable_if_t<metal::is_integral_v<T>, T> simd_reduce_impl(T val) {\n"
    "    return simd_sum(val);\n"
    "  }\n"
    "  template <typename T>\n"
    "  metal::enable_if_t<!metal::is_integral_v<T>, T> simd_reduce_impl(T val) {\n"
    "    return simd_sum(val);\n"
    "  }\n"
    "  U operator()(U a, U b) { return a + b; }\n"
    "};\n"
)


def _sfinae_reduce_source(elem):
    return (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        + _SFINAE_SIMD_REDUCE_STRUCT
        + f"kernel void reduce(device const {elem}* in [[buffer(0)]],\n"
        f"  device {elem}* out [[buffer(1)]],\n"
        "  uint i [[thread_position_in_grid]]) {\n"
        f"    Red<{elem}> op;\n"
        f"    {elem} total = in[i];\n"
        "    out[i] = op.simd_reduce(total);\n"
        "}\n"
    )


def test_sfinae_template_param_list_parses_constraint_separately():
    # The `<` disambiguation: a SFINAE non-type parameter whose constraint embeds
    # a comparison (`sizeof(T) < 8`) is parsed as ONE parameter; the bindable type
    # parameter list is just `T` and the constraint text is recorded apart.
    pp = MetalPreprocessor()
    text = "typename T, metal::enable_if_t<sizeof(T) < 8, bool> = true"
    assert pp._template_parameter_names(text) == ["T"]
    assert pp._template_parameter_constraints(text) == [
        "metal::enable_if_t<sizeof(T) < 8, bool>"
    ]
    # The matching angle for the parameter list is found despite the comparison.
    header = "<" + text + ">"
    assert pp._find_matching_template_param_angle(header, 0) == len(header) - 1
    # The `== 8` variant likewise yields a single bindable `T`, not a spurious one.
    text_eq = "typename T, metal::enable_if_t<sizeof(T) == 8, bool> = true"
    assert pp._template_parameter_names(text_eq) == ["T"]
    # Existing parameter shapes are unchanged.
    assert pp._template_parameter_names("typename U = bool") == ["U"]
    assert pp._template_parameter_defaults("typename U = bool") == {"U": "bool"}
    assert pp._template_parameter_names("typename T, int N") == ["T", "N"]
    assert pp._variadic_template_parameter_names("typename... Args") == {"Args"}


def test_sfinae_simd_reduce_recognized_as_template_methods():
    # Both `simd_reduce` overloads and both `simd_reduce_impl` overloads are
    # recognized as template member methods (bindable `T`), with their SFINAE
    # constraints captured and the return-type SFINAE unwrapped to the value type.
    pp = MetalPreprocessor()
    body = _SFINAE_SIMD_REDUCE_STRUCT.split("struct Red {", 1)[1].rsplit("};", 1)[0]
    (
        _names,
        _types,
        concrete,
        templates,
        _members,
        _ctors,
        _member_function_body_spans,
        _layout_supported,
    ) = pp._split_struct_body("Red", body, 0)
    by_name = {}
    for method in templates:
        by_name.setdefault(method.name, []).append(method)
    assert len(by_name.get("simd_reduce", [])) == 2
    assert len(by_name.get("simd_reduce_impl", [])) == 2
    for method in templates:
        assert method.template_parameters == ["T"]
    reduce_constraints = {
        c for m in by_name["simd_reduce"] for c in m.template_constraints
    }
    assert reduce_constraints == {
        "metal::enable_if_t<sizeof(T) < 8, bool>",
        "metal::enable_if_t<sizeof(T) == 8, bool>",
    }
    for method in by_name["simd_reduce_impl"]:
        # Return-type SFINAE unwrapped to plain `T`; constraint recorded.
        assert method.return_type == "T"
        assert method.return_type_constraint in {
            "metal::is_integral_v<T>",
            "!metal::is_integral_v<T>",
        }


def test_sfinae_constraint_evaluation_size_and_integral_tables():
    # Direct coverage of the size / is_integral tables and constraint evaluation.
    pp = MetalPreprocessor()
    assert pp._sizeof_concrete_type("float") == 4
    assert pp._sizeof_concrete_type("int") == 4
    assert pp._sizeof_concrete_type("long") == 8
    assert pp._sizeof_concrete_type("double") == 8
    assert pp._sizeof_concrete_type("half") == 2
    assert pp._sizeof_concrete_type("float4") == 16
    assert pp._is_integral_concrete_type("int") is True
    assert pp._is_integral_concrete_type("uint") is True
    assert pp._is_integral_concrete_type("float") is False
    assert pp._is_integral_concrete_type("half") is False
    less8 = "metal::enable_if_t<sizeof(T) < 8, bool>"
    eq8 = "metal::enable_if_t<sizeof(T) == 8, bool>"
    assert pp._evaluate_template_constraint(less8, {"T": "float"}) is True
    assert pp._evaluate_template_constraint(less8, {"T": "long"}) is False
    assert pp._evaluate_template_constraint(eq8, {"T": "double"}) is True
    assert pp._evaluate_template_constraint(eq8, {"T": "int"}) is False
    assert (
        pp._evaluate_template_constraint("metal::is_integral_v<T>", {"T": "int"})
        is True
    )
    assert (
        pp._evaluate_template_constraint("!metal::is_integral_v<T>", {"T": "float"})
        is True
    )
    assert (
        pp._evaluate_template_constraint(
            "metal::is_floating_point_v<T>", {"T": "float"}
        )
        is True
    )
    assert (
        pp._evaluate_template_constraint("metal::is_same_v<T, float>", {"T": "float"})
        is True
    )
    # Numeric convertibility follows Metal's implicit scalar rules. Bfloat is
    # explicitly constructible from ordinary floating point but is not an
    # implicit destination; it may widen back to float. Aggregate destinations
    # remain conservatively non-convertible.
    assert (
        pp._evaluate_template_constraint(
            "metal::is_convertible_v<T, float>", {"T": "float"}
        )
        is True
    )
    assert (
        pp._evaluate_template_constraint(
            "metal::is_convertible_v<T, bfloat16_t>", {"T": "float"}
        )
        is False
    )
    assert (
        pp._evaluate_template_constraint(
            "metal::is_convertible_v<T, float>", {"T": "bfloat16_t"}
        )
        is True
    )
    assert (
        pp._evaluate_template_constraint(
            "metal::is_convertible_v<T, complex64_t>", {"T": "float"}
        )
        is False
    )
    # A distinct unsupported constraint still fails closed.
    with pytest.raises(MetalPreprocessor._UnrecognizedConstraint):
        pp._evaluate_template_constraint(less8, {"T": "complex64_t"})


@pytest.mark.parametrize(
    "elem,impl_suffix",
    [
        ("float", "float"),  # sizeof 4 -> <8 ; non-integral simd_reduce_impl
        ("int", "int"),  # sizeof 4 -> <8 ; integral simd_reduce_impl
    ],
)
def test_sfinae_simd_reduce_selects_less8_overload_and_lowers_chain(elem, impl_suffix):
    # `T` of size 4 selects the sizeof<8 overload, whose body calls
    # `simd_reduce_impl` — the second SFINAE layer is resolved too, so the whole
    # chain lowers to free functions with no dangling call.
    output = MetalPreprocessor().preprocess(_sfinae_reduce_source(elem))
    reduce_fn = (
        f"{elem} Red_{elem}__simd_reduce__{elem}"
        f"(thread Red_{elem}& self, {elem} val)"
    )
    assert reduce_fn in output
    assert f"Red_{elem}__simd_reduce_impl__{impl_suffix}" in output
    assert f"Red_{elem}__simd_reduce__{elem}(op, total)" in output
    # No dangling receiver call survives.
    assert "op.simd_reduce(" not in output
    # The lowered `simd_reduce` free function calls the LOWERED impl, not a bare
    # `simd_reduce_impl(...)`. (A bare `simd_reduce_impl(` legitimately remains in
    # the leftover PRIMARY template body, which the downstream parser drops.)
    reduce_body = output.split(reduce_fn, 1)[1].split("}", 1)[0]
    assert "self" in reduce_body  # receiver threaded into the internal call
    assert re.search(r"(?<![\w_])simd_reduce_impl\s*\(", reduce_body) is None
    # The only call sites of the bare impl name are inside `template <` blocks.
    for match in re.finditer(r"(?<![\w_])simd_reduce_impl\s*\(", output):
        preceding = output[: match.start()]
        assert "template <" in preceding.rsplit("struct", 1)[-1]


@pytest.mark.parametrize("elem", ["long", "double"])
def test_sfinae_simd_reduce_selects_eq8_overload(elem):
    # `T` of size 8 selects the sizeof==8 overload, whose body combines elements
    # with `operator()` (lowered to the concrete call operator) and never calls
    # `simd_reduce_impl`.
    output = MetalPreprocessor().preprocess(_sfinae_reduce_source(elem))
    reduce_fn = (
        f"{elem} Red_{elem}__simd_reduce__{elem}"
        f"(thread Red_{elem}& self, {elem} val)"
    )
    assert reduce_fn in output
    assert f"Red_{elem}__simd_reduce__{elem}(op, total)" in output
    # The ==8 body's `operator()(...)` is lowered to the concrete free function.
    assert f"Red_{elem}__operator_call(self," in output
    # The ==8 overload does not call simd_reduce_impl, so the lowered free
    # function body contains no impl call and NO lowered impl is emitted.
    reduce_body = output.split(reduce_fn, 1)[1].split("}", 1)[0]
    assert "simd_reduce_impl" not in reduce_body
    assert f"Red_{elem}__simd_reduce_impl" not in output
    assert "op.simd_reduce(" not in output


@pytest.mark.parametrize(
    ("elem", "expected_call"),
    [
        ("long", "Select_long__operator_call__long(self, val, val)"),
        (
            "complex64_t",
            "Select_complex64_t__operator_call(self, val, val)",
        ),
    ],
)
def test_sfinae_internal_operator_call_selects_exact_concrete_or_template_overload(
    elem,
    expected_call,
):
    # The sizeof==8 helper has both a concrete complex specialization and a
    # constrained integral template available. Internal implicit-this calls must
    # use the same exact argument matching as ordinary receiver calls: long takes
    # the materialized template, while complex64_t takes the concrete body.
    code = f"""
    struct complex64_t {{
      float real;
      float imag;
    }};

    template <typename U>
    struct Select {{
      template <typename T, metal::enable_if_t<sizeof(T) == 8, bool> = true>
      T reduce(T val) {{
        return operator()(val, val);
      }}

      template <typename T>
      metal::enable_if_t<metal::is_integral_v<T>, T> operator()(T a, T b) {{
        return a < b ? a : b;
      }}

      template <>
      complex64_t operator()(complex64_t a, complex64_t b) {{
        return a;
      }}
    }};

    kernel void reduce(
        device const {elem}* in [[buffer(0)]],
        device {elem}* out [[buffer(1)]]) {{
      Select<{elem}> op;
      out[0] = op.reduce(in[0]);
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert expected_call in output
    if elem == "long":
        reduce_body = output.split("long Select_long__reduce__long", 1)[1].split(
            "}", 1
        )[0]
        assert "Select_long__operator_call(self," not in reduce_body


def test_sfinae_simd_reduce_selects_eq8_for_proven_aggregate_layout():
    # A concrete two-float aggregate has a proven Metal size/alignment contract,
    # so sizeof(T) == 8 selects the same overload as an eight-byte scalar.
    code = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct complex64_t { float real; float imag; };\n"
        + _SFINAE_SIMD_REDUCE_STRUCT
        + "kernel void reduce(device const complex64_t* in [[buffer(0)]],\n"
        "  device complex64_t* out [[buffer(1)]],\n"
        "  uint i [[thread_position_in_grid]]) {\n"
        "    Red<complex64_t> op;\n"
        "    complex64_t total = in[i];\n"
        "    out[i] = op.simd_reduce(total);\n"
        "}\n"
    )

    output = MetalPreprocessor().preprocess(code)

    assert (
        "complex64_t Red_complex64_t__simd_reduce__complex64_t("
        "thread Red_complex64_t& self, complex64_t val)" in output
    )
    assert "Red_complex64_t__operator_call(self," in output
    assert "Red_complex64_t__simd_reduce_impl" not in output
    assert "op.simd_reduce(" not in output


def test_sfinae_simd_reduce_unproven_aggregate_layout_clean_fails():
    # Pointer-bearing aggregate layout is deliberately not inferred.  The
    # overload set therefore remains unresolved rather than guessing a size.
    code = (
        "#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "struct Opaque { device float* value; };\n"
        + _SFINAE_SIMD_REDUCE_STRUCT
        + "kernel void reduce(device const Opaque* in [[buffer(0)]],\n"
        "  device Opaque* out [[buffer(1)]],\n"
        "  uint i [[thread_position_in_grid]]) {\n"
        "    Red<Opaque> op;\n"
        "    Opaque total = in[i];\n"
        "    out[i] = op.simd_reduce(total);\n"
        "}\n"
    )
    with pytest.raises(MetalStructMethodError) as excinfo:
        MetalPreprocessor().preprocess(code)
    assert excinfo.value.method_name == "simd_reduce"
    assert (
        excinfo.value.project_diagnostic_code == "project.translate.metal-struct-method"
    )
    call_text = "simd_reduce(total)"
    call_offset = code.index(call_text)
    call_line_start = code.rfind("\n", 0, call_offset)
    location = excinfo.value.source_location
    assert location["line"] == code.count("\n", 0, call_offset) + 1
    assert location["column"] == call_offset - call_line_start
    assert location["length"] == len(call_text)
    assert location["endLine"] == location["line"]
    assert location["endColumn"] == location["column"] + len(call_text)


def test_sfinae_simd_reduce_full_pipeline_to_hlsl():
    # End-to-end: the sizeof<8 + is_integral chain for T=float translates to HLSL
    # with `simd_sum` -> `WaveActiveSum` and no dangling simd_reduce calls.
    from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
    from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
    from crosstl.translator.lexer import Lexer as CrossGLLexer
    from crosstl.translator.parser import Parser as CrossGLParser

    pre = MetalPreprocessor().preprocess(_sfinae_reduce_source("float"))
    assert "Red_float__simd_reduce__float(thread Red_float& self, float val)" in pre
    tokens = MetalLexer(pre).tokenize()
    ast = MetalParser(tokens).parse()
    crossgl = MetalToCrossGLConverter(threadgroup_size=32).generate(ast)
    parsed = CrossGLParser(CrossGLLexer(crossgl).get_tokens()).parse()
    hlsl = HLSLCodeGen().generate(parsed)
    assert "op.simd_reduce(" not in hlsl
    assert re.search(r"(?<![\w_])simd_reduce\s*\(", hlsl) is None
    assert "WaveActiveSum" in hlsl


def test_preprocessor_elides_stateless_compile_time_global_calls():
    source = """
    struct Logger {
      constexpr Logger(constant char*, constant char*) constant {}

      template <typename... Args>
      void log_debug(constant char*, Args...) const {
        trap();
      }

      template <typename... Args>
      void log_debug(constant char*, Args...) const constant {}
    };

    constant Logger logger("subsystem", "kernel");

    int bump(device int* output) {
      output[0] += 1;
      return output[0];
    }

    kernel void compute(device int* output [[buffer(0)]]) {
      logger.log_debug("value=%d", bump(output));
      logger.log_debug("plain=%d", output[0]);
    }
    """

    output = MetalPreprocessor().preprocess(source)

    assert "constant Logger logger" not in output
    assert "logger.log_debug" not in output
    assert "bump(output);" in output
    assert output.count("bump(output)") == 1
    assert len(re.findall(r"(?m)^\s*output\[0\];$", output)) == 1
    assert "trap();" not in output


def test_preprocessor_elided_call_evaluates_multiple_arguments_once():
    source = """
    struct Logger {
      constexpr Logger() constant {}

      template <typename... Args>
      void log_debug(constant char*, Args...) const constant {}
    };

    constant Logger logger;

    int bump(device int* output) {
      output[0] += 1;
      return output[0];
    }

    kernel void compute(device int* output [[buffer(0)]]) {
      if (output[0] > 0)
        logger.log_debug("values=%d,%d", bump(output), bump(output));
    }
    """

    output = MetalPreprocessor().preprocess(source)

    assert "logger" not in output
    assert output.count("bump(output);") == 2
    assert re.search(
        r"if\s*\(output\[0\]\s*>\s*0\)\s*\{\s*"
        r"bump\(output\);\s*bump\(output\);\s*\}",
        output,
    )


def test_preprocessor_does_not_elide_function_declaration_as_global():
    source = """
    struct Logger {
      constexpr Logger(constant char*) constant {}
    };

    constant Logger make_logger(constant char*);
    """

    output = MetalPreprocessor().preprocess(source)

    assert "constant Logger make_logger(constant char*);" in output


def test_preprocessor_elides_calls_between_extern_declaration_and_definition():
    source = """
    struct Logger {
      constexpr Logger() constant {}
      void log_debug(constant char*) const constant {}
    };

    extern constant Logger logger;

    kernel void compute(device int* output [[buffer(0)]]) {
      logger.log_debug("message");
      output[0] = 1;
    }

    constant Logger logger{};
    """

    output = MetalPreprocessor().preprocess(source)

    assert "extern constant Logger logger" not in output
    assert "constant Logger logger" not in output
    assert "logger.log_debug" not in output
    assert "output[0] = 1;" in output


@pytest.mark.parametrize("member", ["int state;", "uint state : 1;"])
def test_preprocessor_preserves_stateful_compile_time_globals(member):
    source = f"""
    struct Logger {{
      {member}
      constexpr Logger() constant {{}}
    }};

    constant Logger logger;
    kernel void compute() {{}}
    """

    output = MetalPreprocessor().preprocess(source)

    assert "constant Logger logger;" in output
    assert member in output


@pytest.mark.parametrize(
    ("source", "reason", "effect"),
    [
        (
            """
            struct Logger {
              constexpr Logger() constant { trap(); }
            };
            constant Logger logger;
            kernel void compute() {}
            """,
            "constructor-has-effects",
            "trap-or-termination",
        ),
        (
            """
            struct Logger {
              constexpr Logger() constant {}
              void log_debug(constant char*) const constant;
            };
            constant Logger logger;
            kernel void compute() { logger.log_debug("message"); }
            """,
            "method-body-unresolved",
            None,
        ),
        (
            """
            struct Logger {
              constexpr Logger() constant {}
            };
            constant Logger logger;
            kernel void compute() { constant Logger* observed = &logger; }
            """,
            "identity-observed",
            "object-identity",
        ),
        (
            """
            struct Logger {
              constexpr Logger() constant {}
              void log_debug(constant char*) const constant { printf("real"); }
            };
            constant Logger logger;
            kernel void compute() { logger.log_debug("message"); }
            """,
            "method-has-effects",
            "function-call",
        ),
        (
            """
            struct Logger {
              constexpr Logger() constant {}
              ~Logger() { trap(); }
            };
            constant Logger logger;
            kernel void compute() {}
            """,
            "destructor-has-effects",
            "trap-or-termination",
        ),
        (
            """
            struct Logger {
              constexpr Logger() constant {}
              int value() const constant { return 1; }
            };
            constant Logger logger;
            kernel void compute() { logger.value(); }
            """,
            "method-returns-value",
            "returned-value",
        ),
        (
            """
            constant char* category();
            struct Logger {
              constexpr Logger(constant char*) constant {}
            };
            constant Logger logger(category());
            kernel void compute() {}
            """,
            "initializer-effect-unproven",
            "initializer-evaluation",
        ),
    ],
)
def test_preprocessor_stateless_global_proof_fails_closed(source, reason, effect):
    with pytest.raises(MetalStatelessGlobalElisionError) as exc_info:
        MetalPreprocessor().preprocess(source)

    diagnostic = exc_info.value
    assert diagnostic.project_diagnostic_code == (
        "project.translate.metal-stateless-global-unsafe"
    )
    assert diagnostic.missing_capabilities == ("metal.stateless-global-elision",)
    assert diagnostic.global_name == "logger"
    assert diagnostic.type_name == "Logger"
    assert diagnostic.reason == reason
    assert diagnostic.effect == effect
    assert diagnostic.source_location["line"] > 0
    assert diagnostic.source_location["column"] > 0
    assert diagnostic.source_location["length"] > 0


def test_static_assertion_resolves_file_constant_after_preserved_directives():
    source = """
    #include <metal_atomic>
    #include <metal_simdgroup>

    static constant constexpr const uint8_t simd_size = 32;

    kernel void reduce(device bool* out [[buffer(0)]]) {
      constexpr int n_simdgroups = 8;
      constexpr short tgp_size = n_simdgroups * simd_size;
      constexpr short n_reads = (32 * 32) / tgp_size;
      constexpr int n_outputs = 32 / n_simdgroups;
      static_assert(
          32 != 32 || n_outputs == n_reads,
          "The tiled read counts must match.");
      out[0] = n_reads == 4;
    }
    """

    output = MetalPreprocessor()._evaluate_static_assertions(source)

    assert "static_assert" not in output
    assert "constexpr short n_reads" in output


def test_preprocessor_late_constexpr_fold_rejects_hidden_namespace_helper():
    code = """
    namespace hidden {
    template <int Value>
    constexpr int hidden_value() { return Value; }
    }

    kernel void visibility_probe(device int* out [[buffer(0)]]) {
        out[0] = hidden_value<7>();
    }
    """

    output = MetalPreprocessor()._fold_proven_explicit_static_constexpr_calls(code)

    assert "hidden_value<7>()" in output
    assert "out[0] = 7" not in output


def test_preprocessor_does_not_materialize_hidden_namespace_template_call():
    code = """
    namespace outer::hidden {
    template <int Value>
    constexpr int hidden_value() { return Value; }
    }

    kernel void visibility_probe(device int* out [[buffer(0)]]) {
        out[0] = hidden::hidden_value<7>();
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "hidden::hidden_value<7>()" in output
    assert "hidden_value_7" not in output


def test_preprocessor_using_namespace_must_precede_template_call():
    code = """
    namespace hidden {
    template <int Value>
    constexpr int hidden_value() { return Value; }
    }

    kernel void visibility_probe(device int* out [[buffer(0)]]) {
        out[0] = hidden_value<7>();
    }
    using namespace hidden;
    """

    output = MetalPreprocessor().preprocess(code)

    assert "hidden_value<7>()" in output
    assert "hidden_value_7" not in output


@pytest.mark.parametrize(
    "call_context",
    [
        pytest.param(
            """
            namespace hidden {
            kernel void visibility_probe(device int* out [[buffer(0)]]) {
                out[0] = hidden_value<7>();
            }
            }
            """,
            id="same-namespace",
        ),
        pytest.param(
            """
            kernel void visibility_probe(device int* out [[buffer(0)]]) {
                out[0] = hidden::hidden_value<7>();
            }
            """,
            id="qualified",
        ),
        pytest.param(
            """
            using namespace hidden;
            kernel void visibility_probe(device int* out [[buffer(0)]]) {
                out[0] = hidden_value<7>();
            }
            """,
            id="prior-using-directive",
        ),
    ],
)
def test_preprocessor_materializes_lexically_visible_namespace_template_call(
    call_context,
):
    code = """
        namespace hidden {
        template <int Value>
        constexpr int hidden_value() { return Value; }
        }
        """ + call_context

    output = MetalPreprocessor().preprocess(code)

    assert "hidden_value_7();" in output
    assert "constexpr int hidden_value_7() { return 7; }" in output


def test_preprocessor_resolves_unqualified_remove_cv_in_concrete_trait_result():
    code = """
    #include <metal_stdlib>
    using namespace metal;

    template <typename T>
    struct pointer_element {};

    template <typename T>
    struct pointer_element<device T*> {
        using type = remove_cv_t<T>;
    };
    """
    preprocessor = MetalPreprocessor()
    traits = preprocessor._find_template_type_traits(code)

    assert (
        preprocessor._resolve_template_type_trait(
            "typename pointer_element<device bfloat*>::type",
            traits,
        )
        == "bfloat"
    )


def test_preprocessor_materializes_enabled_free_function_sfinae_fallback():
    code = """
    template <
        typename T,
        metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    inline bool isnan(T value) {
      return false;
    }

    [[kernel]] void k(device bool* out [[buffer(0)]]) {
      int value = 1;
      out[0] = isnan(value);
    }
    """

    preprocessor = MetalPreprocessor()
    (template,) = preprocessor._find_template_functions(code)
    assert template.template_constraints == [
        "metal::enable_if_t<metal::is_integral_v<T>, bool>"
    ]

    output = preprocessor.preprocess(code)

    assert "template <" not in output
    assert "inline bool isnan_int(int value)" in output
    assert "out[0] = isnan_int(value);" in output


def test_preprocessor_rejects_disabled_free_function_sfinae_for_native_overload():
    code = """
    using namespace metal;
    template <
        typename T,
        metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    inline bool isnan(T value) {
      return false;
    }

    [[kernel]] void k(device bool* out [[buffer(0)]]) {
      float value = 1.0f;
      out[0] = isnan(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "template <" not in output
    assert "isnan_float" not in output
    assert "return false" not in output
    assert "out[0] = isnan(value);" in output


def test_preprocessor_rejects_unknown_free_function_sfinae_constraint():
    code = """
    template <typename T, metal::enable_if_t<is_supported_v<T>, bool> = true>
    inline bool classify(T value) {
      return true;
    }

    [[kernel]] void k(device bool* out [[buffer(0)]]) {
      float value = 1.0f;
      out[0] = classify(value);
    }
    """

    with pytest.raises(
        MetalTemplateSpecializationError,
        match="viable SFINAE constraint is not recognized",
    ) as excinfo:
        MetalPreprocessor().preprocess(code)

    assert excinfo.value.callee_template == "classify"
    assert excinfo.value.requested_signature == "classify(value)"


def test_preprocessor_selects_unique_free_function_sfinae_overload_and_fails_ambiguous():
    code = """
    template <
        typename T,
        metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    inline bool classify(T value) {
      return true;
    }

    template <
        typename T,
        metal::enable_if_t<!metal::is_integral_v<T>, bool> = true>
    inline bool classify(T value) {
      return false;
    }

    [[kernel]] void k(device bool* out [[buffer(0)]]) {
      float value = 1.0f;
      out[0] = classify(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)
    assert "inline bool classify_float(float value)" in output
    assert "out[0] = classify_float(value);" in output
    assert "return false;" in output
    assert "return true;" not in output

    ambiguous = code.replace(
        "metal::enable_if_t<!metal::is_integral_v<T>, bool>",
        "metal::enable_if_t<true, bool>",
    ).replace(
        "metal::enable_if_t<metal::is_integral_v<T>, bool>",
        "metal::enable_if_t<true, bool>",
    )
    with pytest.raises(
        MetalTemplateSpecializationError,
        match="multiple constrained overloads are enabled",
    ):
        MetalPreprocessor().preprocess(ambiguous)


@pytest.mark.parametrize(
    "competitor",
    [
        "int select_value(int value) { return 2; }",
        "int select_value(int value);",
        "int select_value(int value, int other = 0);",
        "int select_value(int value, ...);",
    ],
)
def test_preprocessor_keeps_calls_of_exact_non_template_overloads(competitor):
    code = f"""
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) {{ return 1; }}
    {competitor}
    [[kernel]] void k(device int* out [[buffer(0)]]) {{
      int value = 1;
      out[0] = select_value(value);
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert "out[0] = select_value(value);" in output
    assert "select_value_int" not in output


@pytest.mark.parametrize(
    "competitor",
    [
        "int select_value(thread const int& value);",
        "template <typename T> int select_value(T value) { return 2; }",
        "template <typename T> int select_value(T value);",
        "namespace other { int select_value(int value); } using namespace other;",
    ],
)
def test_preprocessor_diagnoses_competing_free_function_sfinae_overloads(competitor):
    code = f"""
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) {{ return 1; }}
    {competitor}
    [[kernel]] void k(device int* out [[buffer(0)]]) {{
      int value = 1;
      out[0] = select_value(value);
    }}
    """

    with pytest.raises(
        MetalTemplateSpecializationError,
        match="competing free-function overload has unproven precedence",
    ) as excinfo:
        MetalPreprocessor().preprocess(code)

    assert excinfo.value.callee_template == "select_value"
    assert excinfo.value.requested_signature == "select_value(value)"
    assert "distinct name" in excinfo.value.suggested_action


def test_exact_constrained_template_outranks_a_converting_competitor():
    # select_value<int>(int) is an exact match; select_value(float) needs an
    # int-to-float conversion, so the template is the better function.
    code = """
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) { return 1; }
    int select_value(float value);
    [[kernel]] void k(device int* out [[buffer(0)]]) {
      int value = 1;
      out[0] = select_value(value);
    }
    """
    output = MetalPreprocessor().preprocess(code)
    assert "out[0] = select_value_int(value);" in output
    assert "int select_value_int(int value) { return 1; }" in output


@pytest.mark.parametrize(
    "unrelated",
    [
        "int select_value(int value, int other);",
        "int select_value();",
        "namespace other { int select_value(int value); }",
        "struct Other { int select_value(int value) { return 2; } };",
        "template <typename T> int select_value(T value, int other);",
        "int other(int value) { return select_value(value); }",
        "int initial = select_value(1);",
    ],
)
def test_preprocessor_excludes_unrelated_sfinae_overload_references(unrelated):
    code = f"""
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) {{ return 1; }}
    {unrelated}
    [[kernel]] void k(device int* out [[buffer(0)]]) {{
      int value = 1;
      out[0] = select_value(value);
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert "out[0] = select_value_int(value);" in output
    assert "int select_value_int(int value)" in output


def test_preprocessor_excludes_later_overload_from_sfinae_resolution():
    code = """
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) { return 1; }
    [[kernel]] void k(device int* out [[buffer(0)]]) {
      int value = 1;
      out[0] = select_value(value);
    }
    int select_value(int value) { return 2; }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "out[0] = select_value_int(value);" in output


def test_preprocessor_preserves_ordinary_overload_when_sfinae_is_disabled():
    code = """
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) { return 1; }
    int select_value(float value) { return 2; }
    [[kernel]] void k(device int* out [[buffer(0)]]) {
      float value = 1.0f;
      out[0] = select_value(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "out[0] = select_value(value);" in output
    assert "int select_value(float value)" in output
    assert "return 1;" not in output


def test_preprocessor_excludes_ordinary_overload_from_explicit_template_call():
    code = """
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) { return 1; }
    int select_value(int value) { return 2; }
    [[kernel]] void k(device int* out [[buffer(0)]]) {
      int value = 1;
      out[0] = select_value<int>(value);
    }
    """

    output = MetalPreprocessor().preprocess(code)

    assert "out[0] = select_value_int(value);" in output
    assert "int select_value_int(int value)" in output


@pytest.mark.parametrize(
    ("declaration", "parameter", "local", "expected_name"),
    [
        pytest.param(
            "int select_value_int(int value) { return 2; }",
            "",
            "",
            "select_value_int_1",
            id="function",
        ),
        pytest.param(
            "int select_value_int(int value);",
            "",
            "",
            "select_value_int_1",
            id="prototype",
        ),
        pytest.param(
            "",
            ", uint select_value_int [[thread_position_in_grid]]",
            "",
            "select_value_int_1",
            id="parameter",
        ),
        pytest.param(
            "",
            "",
            "int select_value_int = 2;",
            "select_value_int_1",
            id="local",
        ),
        pytest.param(
            "int select_value_int(int value) { return 2; }",
            "",
            "int select_value_int_1 = 3;",
            "select_value_int_2",
            id="occupied-suffix",
        ),
        pytest.param(
            "// select_value_int\n/* select_value_int_1 */",
            "",
            "",
            "select_value_int",
            id="comments-do-not-reserve-names",
        ),
    ],
)
def test_preprocessor_reserves_source_identifiers_for_inferred_sfinae_helpers(
    declaration, parameter, local, expected_name
):
    code = f"""
    template <typename T,
              metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
    int select_value(T value) {{ return 1; }}
    {declaration}
    kernel void k(device int* out [[buffer(0)]]{parameter}) {{
      int value = 7;
      {local}
      out[0] = select_value(value);
      out[1] = select_value(value);
    }}
    """

    output = MetalPreprocessor().preprocess(code)

    assert output == MetalPreprocessor().preprocess(code)
    assert output.count(f"int {expected_name}(int value) {{ return 1; }}") == 1
    assert f"out[0] = {expected_name}(value);" in output
    assert f"out[1] = {expected_name}(value);" in output
    if local:
        assert local in output
    if parameter:
        assert parameter in output
    if declaration and not declaration.startswith("//"):
        assert declaration in output


@pytest.mark.parametrize("backend", ["metal", "directx", "opengl"])
def test_inferred_sfinae_helper_collision_preserves_target_call_identity(
    tmp_path, backend
):
    from crosstl import translate

    source = tmp_path / "helper-collision.metal"
    source.write_text(
        """
        #include <metal_stdlib>
        using namespace metal;

        template <typename T,
                  metal::enable_if_t<metal::is_integral_v<T>, bool> = true>
        int select_value(T value) { return 1; }

        int select_value_int(int value) { return 2; }

        kernel void k(device int* result [[buffer(0)]]) {
            int value = 7;
            result[0] = select_value(value);
            result[1] = select_value_int(value);
            result[2] = select_value(value);
        }
        """,
        encoding="utf-8",
    )

    generated = translate(str(source), backend=backend, format_output=False)

    assert re.search(
        r"int select_value_int\(int value\)\s*\{\s*return 2;\s*\}", generated
    )
    assert (
        len(
            re.findall(
                r"int select_value_int_1\(int value\)\s*\{\s*return 1;\s*\}", generated
            )
        )
        == 1
    )
    assert "result[0] = select_value_int_1(value);" in generated
    assert "result[1] = select_value_int(value);" in generated
    assert "result[2] = select_value_int_1(value);" in generated


@pytest.mark.parametrize("spelling", ("bfloat", "bfloat16", "bfloat16_t"))
def test_preprocessor_type_traits_accept_native_bfloat_spellings(spelling):
    # MLX declares `typedef bfloat bfloat16_t`, so resolved template arguments
    # reach trait evaluation with Metal's native spelling.
    pp = MetalPreprocessor()
    assert pp._is_floating_point_concrete_type(spelling) is True
    assert pp._is_integral_concrete_type(spelling) is False
    assert pp._is_signed_concrete_type(spelling) is True
    assert pp._scalar_and_width(
        f"{spelling}4" if spelling == "bfloat" else spelling
    ) == (
        "bfloat16_t",
        4 if spelling == "bfloat" else 1,
    )
    assert (
        pp._evaluate_template_constraint(
            "metal::is_floating_point_v<T>", {"T": spelling}
        )
        is True
    )
