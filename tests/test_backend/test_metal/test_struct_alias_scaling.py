"""Struct-scoped alias canonicalization resolves only the aliases a type spells.

A module with many template instantiations has hundreds of concrete structs with ``using`` aliases, and the importer
canonicalizes thousands of short type strings against all of them. Resolving every alias of every struct for each
string, and compiling a pattern for each, cost minutes per module; the result depends only on the aliases the
string names.
"""

from collections.abc import ValuesView

from crosstl.backend.Metal import pattern_cache
from crosstl.backend.Metal.explicit_specialization_aliases import (
    resolve_explicit_specialization_aliases,
)
from crosstl.backend.Metal.preprocessing import struct_scoped_aliases
from crosstl.backend.Metal.preprocessing.support import _MetalTypeAliasBinding
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

STRUCT_COUNT = 60


def _module():
    blocks = [f"""
        struct Block{index} {{
          using value_t = float{index % 4 + 1};
          typedef int index_t;
          using Self = Block{index};
        }};
        """ for index in range(STRUCT_COUNT)]
    return "\n".join(blocks)


def _definitions():
    preprocessor = MetalPreprocessor()
    return preprocessor, preprocessor._find_concrete_struct_definitions(_module())


def _counting(monkeypatch, preprocessor):
    calls = []
    resolve = preprocessor._canonicalize_struct_scoped_type

    def counting(type_text, struct, *args, **kwargs):
        calls.append((type_text, struct.name))
        return resolve(type_text, struct, *args, **kwargs)

    monkeypatch.setattr(preprocessor, "_canonicalize_struct_scoped_type", counting)
    return calls


def test_qualified_aliases_resolve_only_the_aliases_the_text_names(monkeypatch):
    preprocessor, structs = _definitions()
    calls = _counting(monkeypatch, preprocessor)

    resolved = preprocessor._canonicalize_qualified_struct_type_aliases(
        "device Block7::value_t* data, Block3::index_t i", structs
    )

    assert resolved == "device float4* data, int i"
    # Only the two aliases the text spells, once each per owner that declares them.
    assert {name for name, _owner in calls} <= {"value_t", "index_t"}
    assert len(calls) <= 2 * STRUCT_COUNT


def test_text_without_struct_aliases_resolves_nothing(monkeypatch):
    preprocessor, structs = _definitions()
    calls = _counting(monkeypatch, preprocessor)

    for text in ("float", "uint3", "metal::array<int, 4>", "thread half4&"):
        assert (
            preprocessor._canonicalize_qualified_struct_type_aliases(text, structs)
            == text
        )

    assert calls == []


CHAINS = """
struct Inner { using value_t = half2; };
struct Outer { typedef Inner::value_t inner_t; using Self = Outer; };
struct Wrap { using element_t = Outer::inner_t; };
"""


def test_qualified_alias_chains_resolve_through_later_rewrites():
    # ``Outer::Self::inner_t`` names ``inner_t`` only once ``Outer::Self`` has been rewritten to ``Outer``.
    preprocessor = MetalPreprocessor()
    structs = preprocessor._find_concrete_struct_definitions(CHAINS)

    def resolve(text):
        return preprocessor._canonicalize_qualified_struct_type_aliases(text, structs)

    assert resolve("Outer::Self::inner_t") == "half2"
    assert resolve("Wrap::element_t") == "half2"
    assert (
        resolve("device Wrap::element_t* p, Inner::value_t v")
        == "device half2* p, half2 v"
    )


def test_pattern_cache_compiles_each_pattern_once():
    source = r"(?<![A-Za-z0-9_:])value_t(?=::)"
    assert pattern_cache.pattern(source) is pattern_cache.pattern(source)
    assert pattern_cache.PATTERN_CACHE_SIZE > 512


def test_plain_types_and_bodies_skip_module_wide_struct_scans():
    class Definitions(ValuesView):
        def __iter__(self):
            raise AssertionError("unexpected module-wide lookup")

    class Structs(dict):
        def values(self):
            return Definitions(self)

    processor, definitions = _definitions()
    structs = Structs((s.name, s) for s in definitions)
    for text in ("int", "vec<float, 2>", "detail::Index"):
        assert processor._canonicalize_struct_scoped_type(
            text, definitions[0], structs
        ) == processor._normalize_template_argument_text(text)
    body = "using namespace metal; /* typedef Block0 B; */ return 0;"
    assert processor._collect_struct_type_aliases(body, set(structs), [], structs) == {}


def test_local_rewrites_can_expose_a_qualified_alias_template():
    processor = MetalPreprocessor()
    source = """
        struct Owner { template <typename T> using Item = T; };
        struct Use { using Local = Owner::Item<int>; };
    """
    structs = {s.name: s for s in processor._find_concrete_struct_definitions(source)}

    assert (
        processor._canonicalize_struct_scoped_type("Local", structs["Use"], structs)
        == "int"
    )
    body = "using Local = Owner; Local receiver;"
    aliases = processor._collect_struct_type_aliases(body, set(structs), [], structs)
    assert aliases["Local"][0].target == "Owner"


def test_local_types_resolve_only_names_they_use_at_each_position(monkeypatch):
    source = "\n".join(f"using Unused{i} = int;" for i in range(STRUCT_COUNT))
    source += """
        using Width = short;
        using Scalar = float;
        namespace outer { using Element = Scalar; }
        void first() { typedef int Width; Width a; }
        void second() { Width b; }
    """
    preprocessor = MetalPreprocessor()
    resolve = preprocessor._resolve_struct_type_alias_at
    checked = []

    def record(aliases, name, position):
        checked.append(name)
        return resolve(aliases, name, position)

    monkeypatch.setattr(preprocessor, "_resolve_struct_type_alias_at", record)
    aliases = preprocessor._collect_local_type_alias_bindings(
        source, [(0, len(source))]
    )
    assert checked == ["Scalar"]
    for declaration, width in [("Width a;", "int"), ("Width b;", "short")]:
        checked.clear()
        result = preprocessor._resolve_type_aliases_at(
            "Triple<outer::Element, Width, Width>", aliases, source.index(declaration)
        )
        assert result == f"Triple<float,{width},{width}>"
        assert sorted(checked) == ["Width", "outer::Element"]


def test_plain_aliases_exposed_by_a_qualified_replacement_are_resolved():
    preprocessor = MetalPreprocessor()
    aliases = {
        "Types::Pair": [_MetalTypeAliasBinding(1, 0, 90, "Product<Value, Value>")],
        "Value": [_MetalTypeAliasBinding(0, 0, 90, "float")],
    }
    expanded = preprocessor._resolve_type_aliases_at("Types::Pair*", aliases, 20)
    assert expanded == "Product<float,float>*"


def test_primary_definition_counts_are_local_to_the_module():
    processor = MetalPreprocessor()
    source = """
        template<typename T> struct Select;
        template<typename T> struct Select {};
        template<> struct Select<int> { using type = short; };
        template<> class Select<float> { public: typedef half type; };
        // struct Select {};
        Select<int>::type a;
        Select<float>::type b;
    """
    other = """
        namespace other {
            struct Base {};
            template<typename T> class Select : public Base {};
        }
    """
    ambiguous = source + other
    assert resolve_explicit_specialization_aliases(processor, ambiguous) == ambiguous
    unambiguous = resolve_explicit_specialization_aliases(processor, source)
    assert "short a;" in unambiguous
    assert "half b;" in unambiguous


def test_specialized_member_names_keep_their_qualifiers_and_source_order():
    processor = MetalPreprocessor()
    declarations = """
        struct Tag { using sub = int; };
        template<typename A, typename B> struct PairOf;
        template<typename T> struct MyChoose { using type = float; };
        namespace ns {
            template<typename T> struct Choose;
            template<> struct Choose<int> { using type = short; };
            template<> struct Choose<float> { typedef Tag type; };
        }
    """
    first = "typename ::ns::Choose<int>::type"
    second = "typename ns::\nChoose /* ; < */ <float>::type"
    untouched = """
        MyChoose<int>::type another;
        auto label = "ns::Choose<float>::type";
        using Nested = ns::Choose<float>::type::sub;
    """
    source = f"using Pair = PairOf<{first}, {second}>;"
    tail = "ns::Choose<int>::type value;"
    text = declarations + source + untouched + tail
    expected = (
        declarations + "using Pair = PairOf<short, Tag>;" + untouched + "short value;"
    )
    assert resolve_explicit_specialization_aliases(processor, text) == expected

    # A second specialization in a different namespace disqualifies
    # Choose<int> alone, even when declared after both uses.
    other = """
        namespace other {
            template<typename T> struct Choose;
            template<> struct Choose<int> { using type = int; };
        }
    """
    expected = declarations + f"using Pair = PairOf<{first}, Tag>;" + untouched + tail
    assert (
        resolve_explicit_specialization_aliases(processor, text + other)
        == expected + other
    )

    # A tag declared in a nested scope cannot stand for a file-scope type.
    nested = declarations.replace(
        "struct Tag { using sub = int; };",
        "namespace priv { struct Tag { using sub = int; }; } using namespace priv;",
    )
    text = nested + source + untouched + tail
    expected = (
        nested + f"using Pair = PairOf<short, {second}>;" + untouched + "short value;"
    )
    assert resolve_explicit_specialization_aliases(processor, text) == expected


def test_plain_types_skip_owner_patterns_and_keep_normalization(monkeypatch):
    processor, definitions = _definitions()
    owner = definitions[0]
    structs = {s.name: s for s in definitions}
    seen = []
    original = struct_scoped_aliases.any_name

    def record(names):
        seen.append(names)
        return original(names)

    monkeypatch.setattr(struct_scoped_aliases, "any_name", record)
    for text in ("float", "thread half4&", "vec<float, 2>", "typename Other"):
        assert processor._canonicalize_struct_scoped_type(
            text, owner, structs
        ) == processor._normalize_template_argument_text(text.removeprefix("typename "))
    assert not seen

    def resolve(text):
        return processor._canonicalize_struct_scoped_type(
            text, owner, structs, excluded_aliases={"index_t"}
        )

    assert resolve("index_t") == "index_t"
    assert resolve("Block0::index_t") == "int"
    assert seen


def test_alias_template_search_needs_an_opening_angle(monkeypatch):
    processor = MetalPreprocessor()
    (owner,) = processor._find_concrete_struct_definitions(
        "struct Owner { template<typename T> using Item = T; };"
    )
    scans = []
    original = processor._find_comment_and_literal_spans

    def record(text):
        scans.append(text)
        return original(text)

    monkeypatch.setattr(processor, "_find_comment_and_literal_spans", record)
    resolve = processor._canonicalize_struct_scoped_alias_templates
    plain = "  Item /* keep the spelling */  "
    assert resolve(plain, owner, preserve_formatting=True) == plain
    assert not scans
    source = "Item<int> /* Item<float> */"
    assert resolve(source, owner, preserve_formatting=True) == "int /* Item<float> */"
    assert scans[0] == source
