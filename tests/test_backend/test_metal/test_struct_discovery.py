"""Class scope searches should depend on nesting, not on unrelated siblings."""

from crosstl.backend.Metal.class_scope_calls import class_scope_definitions
from crosstl.backend.Metal.preprocessing import struct_scoped_aliases
from crosstl.backend.Metal.preprocessor import MetalPreprocessor


def test_nested_structs_keep_their_own_members_and_do_not_enclose_siblings():
    source = """
namespace math {
    struct Outer {
        float x = init_x();
        struct Inner {
            float y = init_y();
            struct Deep { float z = init_z(); };
            float w = init_w();
        };
        float a = init_a();
        union Data { float e; int f; };
        float b = init_b();
        Outer(int n) : x(convert(n)) {}
        float method() { return use_x(); }
    };
    struct Another { float c = init_c(); };
}
struct Tail { float d = init_d(); };
"""
    preprocessor = MetalPreprocessor()
    structs = preprocessor._find_concrete_struct_definitions(source)
    assert [item.qualified_name for item in structs] == [
        "math::Outer",
        "math::Outer::Inner",
        "math::Outer::Inner::Deep",
        "math::Outer::Data",
        "math::Another",
        "Tail",
    ]
    # Each initializer must be visited exactly once, in the right scope.
    scopes = class_scope_definitions(preprocessor, source)
    assert [source[slice(*item.span)].strip() for item in scopes] == [
        "float x = init_x();",
        "float y = init_y();",
        "float z = init_z();",
        "float w = init_w();",
        "float a = init_a();",
        "float b = init_b();",
        "Outer(int n) : x(convert(n)) {}",
        "float c = init_c();",
        "float d = init_d();",
    ]


def test_unrelated_definitions_do_not_scan_each_others_spans(monkeypatch):
    class Counted(struct_scoped_aliases._MetalStructDefinition):
        reads = 0

        def __getattribute__(self, name):
            if name == "span":
                Counted.reads += 1
            return super().__getattribute__(name)

    monkeypatch.setattr(struct_scoped_aliases, "_MetalStructDefinition", Counted)

    def reads(n):
        source = "".join(f"struct S{i} {{ int x = value(); }};\n" for i in range(n))
        preprocessor = MetalPreprocessor()
        Counted.reads = 0
        structs = preprocessor._find_concrete_struct_definitions(source)
        assert len(structs) == n
        discovery = Counted.reads
        assert len(class_scope_definitions(preprocessor, source)) == n
        return discovery, Counted.reads - discovery

    small, large = reads(20), reads(80)
    for before, after in zip(small, large):
        # Four times as many independent declarations, with room for fixed costs.
        assert after <= 5 * (before + 1)
