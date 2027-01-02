"""Metal: ``using Mode = Shared::Mode;`` names an enumeration, and ``Mode::Add`` one of its values."""

import pytest

from tests.graphics_compile_helpers import GRAPHICS_TARGETS, compiled
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = [
    target
    for target in ("directx", "opengl", "vulkan", "wgsl", "slang")
    if target in VALUE_TARGETS
]
HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
# Aliases of aliases, in namespaces, in a structure and in blocks; a block's own alias hides the one outside.
ALIASES = HEADER + """
enum Plain { ONE = 1, TWO };
namespace M {
enum class Fail { KEEP = 3, FRAME_ONLY = 4 };
namespace N {
using Test = Fail;
typedef Plain Number;
Test first() { return Test::KEEP; }
}
}
namespace M { namespace N { Test second() { return Test::FRAME_ONLY; } } }
namespace Z { using Again = M::N::Test; }
struct Traits { using mode = M::Fail; mode kept; };
int named(Z::Again test) {
    switch (test) { case Z::Again::KEEP: return 10; case Z::Again::FRAME_ONLY: return 20; }
    return 0;
}
kernel void run(device int* out [[buffer(0)]], const device int* in [[buffer(1)]]) {
    using Local = Z::Again;
    typedef M::N::Number Q;
    Local x = in[0] > 0 ? Local::KEEP : Z::Again::FRAME_ONLY;
    Q q = TWO;
    Traits t;
    t.kept = M::N::Test::KEEP;
    out[0] = int(x) + int(q) * 100;
    { using Local = Plain; Local z = ONE; q = z; }
    out[1] = q;
    out[2] = (x == M::N::first()) + (x == M::N::second()) * 2;
    out[3] = t.kept == Local::KEEP;
    out[4] = named(x) + named(Local::FRAME_ONLY);
    out[5] = static_cast<int>(Z::Again::FRAME_ONLY);
}
"""
# The constant has the name of the enumeration behind its type.
CONSTANT = HEADER + """
namespace Shared {
enum class Mode : uint { Add, Mul = 4, Max };
enum class Other : uint { A, B = 7 };
}
constant uint RAW%s;
using Kind = Shared::Mode;
constant Kind Mode = static_cast<Kind>(RAW);
constant bool MULTIPLIES = Mode == Kind::Mul || Mode == Shared::Mode::Max;
kernel void run(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    Shared::Other other = in[0] & 1 ? Shared::Other::A : Shared::Other::B;
    out[0] = MULTIPLIES ? 2 : uint(Mode) + uint(other);
    out[1] = 5;
    if (Mode == Kind::Add) out[1] += 1;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_aliases(tmp_path, target):
    out = kernel_values(tmp_path, ALIASES, target, [("i", [9] * 6), ("i", [1])], 1)[0]
    assert list(out) == [203, 1, 1, 1, 30, 4]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("raw, expected", [(0, [7, 6]), (4, [2, 5])])
def test_a_constant_named_like_its_enumeration(tmp_path, target, raw, expected):
    source = CONSTANT % f" = {raw}"
    out = kernel_values(tmp_path, source, target, [("I", [9, 9]), ("I", [2])], 1)[0]
    assert list(out) == expected


@pytest.mark.parametrize("target", GRAPHICS_TARGETS)
def test_enumerations_from_function_constants(tmp_path, target):
    source = CONSTANT % " [[function_constant(0)]]"
    assert compiled(tmp_path, source, target, ("compute",))
    assert compiled(tmp_path, ALIASES, target, ("compute",))


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
@pytest.mark.parametrize(
    "declarations, shadow, width, converted",
    [
        (
            "namespace source { enum class Word : uint { item = 7 }; }"
            "namespace a { using Selected = source::Word; }",
            "namespace source { using Word = ushort; }",
            4,
            70003,
        ),
        (
            "namespace source { enum class Word : ushort { item = 7 }; }"
            "namespace a { typedef ::source::Word Selected; }",
            "namespace source { using Word = uint; }",
            2,
            4467,
        ),
        (
            "enum class Word : uint { item = 7 };"
            "namespace a { using Selected = ::Word; }",
            "using Word = ushort;",
            4,
            70003,
        ),
        (
            "enum class Word : uint { item = 7 };"
            "namespace a { using Selected = Word; }",
            "using Word = ushort;",
            4,
            70003,
        ),
        (
            "enum Word : ushort { item = 7 };"
            "namespace a { typedef Word First; using Selected = First; }",
            "typedef uint Word;",
            2,
            4467,
        ),
        (
            "enum class Word : uint { item = 7 };"
            "namespace a { using Word = ushort; using Selected = Word; }",
            "using Word = uchar;",
            2,
            4467,
        ),
        (
            "enum class Word : uint { item = 7 };"
            "namespace a { using Selected = Word; using Word = ushort; }",
            "using Word = uchar;",
            4,
            70003,
        ),
        (
            "enum class Word : ushort { item = 7 };"
            "namespace a { inline uint dummy(uint Word) { return 1u; }"
            "using Selected = Word; }",
            "using Word = uint;",
            2,
            4467,
        ),
        (
            "using Number = ushort;"
            "namespace a { using Number = uint; enum class Selected : Number { item = 7 }; }",
            "using Number = ushort;",
            4,
            70003,
        ),
        (
            "namespace a { typedef ushort Number; enum class Selected : Number { item = 7 }; }",
            "using Number = uint;",
            2,
            4467,
        ),
    ],
)
def test_enum_conversions_and_layout_keep_the_declared_width(
    tmp_path, target, declarations, shadow, width, converted
):
    source = (
        HEADER
        + declarations
        + """
namespace box {
    """
        + shadow
        + """
    inline uint pick(uint high) {
        return uint(::a::Selected(high));
    }
    inline uint cast_word(uint high) {
        return uint(static_cast<::a::Selected>(high));
    }
    inline uint layout_word() {
        return uint(sizeof(::a::Selected) * 10 + alignof(::a::Selected));
    }
    inline uint item_word() { return uint(::a::Selected::item); }
}
kernel void run(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = box::pick(in[0]);
    out[1] = box::cast_word(in[0]);
    out[2] = box::layout_word();
    out[3] = box::item_word();
}
"""
    )
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [9] * 5), ("I", [70003])], 1
    )
    assert result == [converted, converted, 11 * width, 7, 9]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx"])
def test_a_local_type_hides_the_enum_only_while_in_scope(tmp_path, target):
    source = HEADER + """
enum class Word : uint { item = 7 };
kernel void run(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    {
        using Word = ushort;
        using Narrow = Word;
        out[0] = uint(Narrow(in[0]));
    }
    using Wide = Word;
    out[1] = uint(Wide(in[0]));
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [9] * 3), ("I", [70003])], 1
    )
    assert result == [4467, 70003, 9]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_global_enum_paths_preserve_return_and_using(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace ops {
    enum class Word : ushort { item = 7 };
    enum Plain : uint { value = 11 };
    using Alias = Word;
}
inline ops::Word make(uint x) { return ::ops::Word(x); }
inline ops::Word via_alias(uint x) { return::ops::Alias(x); }
inline uint via_import(uint x) { using ::ops::Word; return uint(Word(x)); }
inline uint plain() { return::ops::value; }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(make(x));
    out[1] = uint(via_alias(x + 1u));
    out[2] = via_import(x + 2u);
    out[3] = plain();
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 5), ("I", [70003])], 1
    )
    assert result == [4467, 4468, 4469, 11, 42]
    assert inputs == [70003]
