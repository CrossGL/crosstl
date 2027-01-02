"""A helper can share the spelling of two namespace enums with distinct widths."""

import pytest

import crosstl
from crosstl.backend.Metal.struct_homonyms import (
    AmbiguousStructNameError,
    distinct_struct_homonyms,
)
from crosstl.translator.semantics.sizeof_values import SizeofUnsupportedError
from tests.kernel_value_helpers import kernel_values


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_qualified_enums_keep_their_own_width_next_to_a_helper(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace wide { enum class Word : uint { item = 11 }; }
namespace fn { inline uint Word(uint x) { return x + 3u; } }
namespace cycle {}
namespace bridge { using namespace cycle; using namespace narrow; }
namespace cycle { using namespace bridge; }
namespace relay { using cycle::Word; }
namespace local { using namespace narrow; using wide::Word; }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(::narrow::Word(x));
    out[1] = uint(wide::Word(x));
    out[2] = fn::Word(x++);
    out[3] = uint(cycle::Word(x));
    out[4] = uint(relay::Word(x));
    out[5] = uint(local::Word(x));
    out[6] = 10u * uint(sizeof(bridge::Word)) + uint(alignof(wide::Word));
    out[7] = uint(cycle::Word::item) + 10u * uint(local::Word::item);
    out[8] = x;
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 10), ("I", [70003])], 1
    )
    assert result == [4467, 70003, 70006, 4468, 4468, 70004, 24, 117, 70004, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_later_member_hides_only_later_uses_of_the_import(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace wide { enum class Word : uint { item = 11 }; }
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace bridge { using namespace narrow; }
inline uint early(uint x) { return uint(bridge::Word(x)); }
namespace bridge { enum class Word : uint { item = 23 }; }
namespace route { using namespace wide; }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = early(x);
    out[1] = uint(bridge::Word(x));
    out[2] = uint(bridge::Word::item);
    out[3] = uint(route::Word(x));
    out[4] = uint(sizeof(route::Word));
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 6), ("I", [70003])], 1
    )
    assert result == [4467, 70003, 23, 70003, 4, 42]
    assert inputs == [70003]


_ENUMS = """
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace wide { enum class Word : uint { item = 11 }; }
"""


@pytest.mark.parametrize(
    "owners",
    ["", "using namespace narrow; using namespace wide;"],
    ids=["inaccessible", "ambiguous"],
)
def test_a_helper_in_an_unrelated_namespace_cannot_select_an_enum(tmp_path, owners):
    source = (
        _ENUMS
        + """
namespace fn { inline uint Word(uint x) { return x + 3u; } }
namespace scope { """
        + owners
        + """ }
kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = uint(sizeof(scope::Word));
}
"""
    )
    assert distinct_struct_homonyms(source) == source
    path = tmp_path / "probe.metal"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(SizeofUnsupportedError, match=r"metal_sizeof\(scope::Word\)"):
        crosstl.translate(str(path), backend="opengl", format_output=False)


def test_ambiguous_bare_enum_still_names_both_candidates():
    source = _ENUMS + """
using namespace narrow;
using namespace wide;
inline uint take(uint x) { return uint(Word(x)); }
"""
    with pytest.raises(
        AmbiguousStructNameError,
        match=r"ambiguous: lookup finds narrow::Word and wide::Word",
    ):
        distinct_struct_homonyms(source)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_wide_enum_declared_first_does_not_widen_the_other_constructor(
    tmp_path, target
):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace wide { enum class Word : uint { item = 11 }; }
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace fn { inline uint Word(uint x) { return x + 3u; } }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(wide::Word(x));
    out[1] = uint(narrow::Word(x));
    out[2] = fn::Word(x);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 4), ("I", [70003])], 1
    )
    assert result == [70003, 4467, 70006, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_namespace_aliases_bind_when_declared_and_can_be_shadowed(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace wide { enum class Word : uint { item = 11 }; }
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace fn { inline uint Word(uint x) { return x + 3u; } }
namespace link = narrow;
namespace box {
    namespace early = link;
    namespace link = wide;
    namespace late = link;
    inline uint take(uint x) { return uint(link::Word(x)) + 2u * uint(::link::Word(x)); }
}
namespace first = box::early;
namespace again = first;
namespace route { using namespace box::late; }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(again::Word(x));
    out[1] = uint(box::late::Word(x));
    out[2] = box::take(x);
    out[3] = uint(route::Word(x++));
    out[4] = fn::Word(x);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 6), ("I", [70003])], 1
    )
    assert result == [4467, 70003, 78937, 70003, 70007, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_global_qualifier_after_using_or_return_is_part_of_the_path(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace narrow { enum class Word : ushort { item = 7 }; }
namespace wide { enum class Word : uint { item = 11 }; }
namespace fn { inline uint Word(uint x) { return x + 3u; } }
namespace pick = fn;
namespace link = wide;
namespace box {
    namespace link = narrow;
    using ::link::Word;
    inline uint next(uint x) { return ::pick::Word(x); }
}
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(box::Word(x));
    out[1] = uint(box::link::Word(x));
    out[2] = box::next(x);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 4), ("I", [70003])], 1
    )
    assert result == [70003, 4467, 70006, 42]
    assert inputs == [70003]


@pytest.mark.parametrize(
    "declarations,owner",
    [
        (
            "namespace tiny = future; namespace future { using namespace narrow; }",
            "future",
        ),
        ("namespace tiny = narrow; namespace tiny = wide;", "wide"),
        ("namespace hidden { namespace tiny = narrow; }", "narrow"),
    ],
    ids=["declared-later", "conflicting", "out-of-scope"],
)
def test_invalid_namespace_aliases_keep_the_layout_diagnostic(
    tmp_path, declarations, owner
):
    source = _ENUMS + declarations + """
kernel void probe(device uint* out [[buffer(0)]]) {
    out[0] = uint(sizeof(tiny::Word));
}
"""
    path = tmp_path / "probe.metal"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(SizeofUnsupportedError, match=rf"metal_sizeof\({owner}::Word\)"):
        crosstl.translate(str(path), backend="opengl", format_output=False)
