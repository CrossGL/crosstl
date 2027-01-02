"""An enum's name can denote an ordinary value in a narrower scope."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics.sized_enums import lower_sized_enums
from tests.kernel_value_helpers import kernel_values


def test_a_shared_identifier_is_a_type_only_in_the_callee_slot():
    word = A.IdentifierNode("Word")
    conversion = A.FunctionCallNode(word, [word])
    enum = A.EnumNode("Word", [A.EnumVariantNode("item")], A.NamedType("uint16"))
    program = A.ShaderNode(
        "main",
        A.ExecutionModel.COMPUTE_KERNEL,
        structs=[enum],
        constants=[A.ConstantNode("sample", A.NamedType("Word"), conversion)],
    )
    lower_sized_enums(program, [enum], {"Word::item": 7})
    assert conversion.function is conversion.name
    assert conversion.function.name == "uint16"
    assert conversion.arguments[0] is word
    assert word.name == "Word"


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_value_reads_and_writes_do_not_become_enum_conversions(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
enum class Word : ushort { item = 7 };
inline uint offset(uint x) { return x + 3u; }
inline uint read(uint Word) { return offset(Word) + uint(::Word::item); }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = read(in[0]);
    {
        uint Word = 1u;
        Word = in[0];
        out[1] = Word;
    }
    out[2] = uint(Word(in[0]));
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [9] * 4), ("I", [70003])], 1
    )
    assert result == [70013, 70003, 4467, 9]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_the_parameter_hides_neither_the_enum_nor_its_later_alias(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
enum class Word : ushort { item = 7 };
namespace a {
    inline uint pass_through(uint Word) { return Word; }
    using Selected = Word;
}
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    using Word = uint;
    out[0] = a::pass_through(in[0]);
    out[1] = uint(::a::Selected(in[0]));
    out[2] = uint(sizeof(::a::Selected));
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [9] * 4), ("I", [70003])], 1
    )
    assert result == [70003, 4467, 2, 9]
    assert inputs == [70003]
