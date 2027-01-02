"""Look up Metal aliases at a block's using-directives, including inside type expressions."""

import pytest

from crosstl.backend.Metal.crossgl_codegen.support import (
    MetalAliasTemplateResolutionError,
    MetalScalarAliasResolutionError,
)
from crosstl.backend.Metal.MetalCrossGLCodeGen import MetalToCrossGLConverter
from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser

_SOURCE = """
#include <metal_stdlib>
using namespace metal;
namespace base {
    using Word = uint;
    using Scale = float;
    template<typename T> using Alias = uint;
    template<typename T> using Conv = float;
}
using namespace base;
namespace box {
    namespace inner {
        using Word = ushort;
        using Scale = int;
        template<typename T> using Alias = ushort;
        template<typename T> using Conv = int;
    }
    namespace other {
        using Word = uint;
        template<typename T> using Alias = uint;
    }
    template<typename T> using Keep = Alias<T>;
    DECLARATIONS
    inline float pick(Word arg) { BODY }
}
kernel void probe(device float* out [[buffer(0)]]) { out[0] = box::pick(1u); }
"""


def _convert(body, converter=None, declarations=""):
    source = _SOURCE.replace("DECLARATIONS", declarations).replace("BODY", body)
    return _render(source, converter)


def _render(source, converter=None):
    tokens = MetalLexer(source).tokenize()
    program = MetalParser(tokens).parse()
    if converter is None:
        converter = MetalToCrossGLConverter()
    return converter.generate(program)


@pytest.mark.parametrize(
    "expression,outer,inner",
    [
        ("sizeof(Word)", "4", "2"),
        ("sizeof(Alias<int>)", "4", "2"),
        ("alignof(Word)", "4", "2"),
        ("Scale(2.5f)", "float(2.5f)", "int(2.5f)"),
        ("Conv<float>(2.5f)", "float(2.5f)", "int(2.5f)"),
    ],
)
def test_only_the_enclosed_use_sees_the_import(expression, outer, inner):
    code = _convert(f"""
        float first = float({expression});
        {{
            using namespace inner;
            first += float({expression});
        }}
        return first + float({expression});
    """)
    assert f"float first = float({outer});" in code
    assert f"first += float({inner});" in code
    assert f"return first + float({outer});" in code


def test_an_import_does_not_retype_earlier_declarations():
    code = _convert("""
        Word old[3];
        array<Alias<int>, 3> items;
        using Saved = Alias<int>;
        using namespace inner;
        Word fresh;
        return float(sizeof(arg)) + float(sizeof(old)) + float(sizeof(items))
             + float(sizeof(Saved)) + float(sizeof(fresh));
    """)
    assert "return float(4) + float(12) + float(12) + float(4) + float(2);" in code


def test_member_types_and_extents_see_the_imports_at_their_declarations():
    code = _convert(
        """
        Previous old;
        using namespace inner;
        struct Current { Word field; };
        Current fresh;
        return float(sizeof(old.field)) + float(sizeof(old.items[1]))
             + float(alignof(Previous)) + float(sizeof(Previous))
             + float(sizeof(Extent)) + float(sizeof(fresh.field));
        """,
        declarations="""
        struct Previous { Word field; Alias<int> items[2]; };
        struct Extent { uint data[sizeof(Word)]; };
        """,
    )
    assert (
        "return float(4) + float(4) + float(4) + float(12) + float(16) + float(2);"
        in code
    )


def test_members_remain_unambiguous_when_local_imports_conflict():
    code = _convert(
        """
        using namespace inner;
        using namespace other;
        Previous value;
        return float(sizeof(value.field)) + float(sizeof(Previous));
        """,
        declarations="struct Previous { Word field; };",
    )
    assert "return float(4) + float(4);" in code


def test_an_alias_target_keeps_its_own_declaration_context():
    code = _convert("""
        using namespace inner;
        return float(sizeof(Keep<int>)) + float(sizeof(::base::Word)) + float(sizeof(Alias<int>));
    """)
    assert "return float(4) + float(4) + float(2);" in code


def test_switch_clauses_share_imports_until_the_closing_brace():
    code = _convert("""
        float v;
        switch (2) {
            case 0: using namespace inner; v = 1.0f; break;
            case sizeof(Word): v = float(sizeof(Alias<float>)); break;
            default: v = 0.0f;
        }
        return v + float(sizeof(Word));
    """)
    assert "case 2:" in code
    assert "v = float(2);" in code
    assert "return v + float(4);" in code


@pytest.mark.parametrize(
    "name,error",
    [
        ("Word", MetalScalarAliasResolutionError),
        ("Alias<float>", MetalAliasTemplateResolutionError),
    ],
)
def test_conflicting_imports_refuse_only_the_ambiguous_use(name, error):
    converter = MetalToCrossGLConverter()
    with pytest.raises(error, match="lookup is ambiguous"):
        _convert(
            f"using namespace inner; using namespace other; return float(sizeof({name}));",
            converter,
        )
    assert "return float(4);" in _convert(f"return float(sizeof({name}));", converter)


_ENUM = "enum class Word : uint { item = 17 };"
_SCALAR = "using Word = ushort;"


def _with_import(outer, inner, body):
    return _render(f"""
        #include <metal_stdlib>
        using namespace metal;
        namespace base {{ {outer} }}
        using namespace base;
        namespace box {{
            namespace child {{ {inner} }}
            inline float pick() {{ {body} }}
        }}
        kernel void probe(device float* out [[buffer(0)]]) {{ out[0] = box::pick(); }}
    """)


@pytest.mark.parametrize("outer", [_ENUM, "struct Word { uint data; };"])
def test_an_import_cannot_change_the_layout_of_an_earlier_named_type(outer):
    code = _with_import(
        outer,
        _SCALAR,
        """
        using Saved = Word;
        Word prior[2];
        using namespace child;
        Word after;
        return float(sizeof(Saved)) + float(sizeof(prior)) + float(sizeof(after));
    """,
    )
    assert "return float(4) + float(8) + float(2);" in code


@pytest.mark.parametrize("alias", ["using Saved = Word;", "typedef Word Saved;"])
def test_an_enum_alias_keeps_its_values_and_constructor_across_an_import(alias):
    code = _with_import(
        _ENUM,
        _SCALAR,
        f"""
        {alias}
        using namespace child;
        uint high = 70003u;
        return float(uint(Saved(high))) + float(uint(Word(high))) + float(uint(Saved::item));
    """,
    )
    assert (
        "float(uint(Word(high))) + float(uint(uint16(high))) + float(uint(Word::item))"
        in code
    )


def test_an_earlier_scalar_alias_keeps_its_constructor_after_importing_an_enum():
    code = _with_import(
        _SCALAR,
        _ENUM,
        """
        using Saved = Word;
        using namespace child;
        uint high = 70003u;
        return float(uint(Saved(high))) + float(uint(Word(high)));
    """,
    )
    assert "float(uint(uint16(high))) + float(uint(Word(high)))" in code
