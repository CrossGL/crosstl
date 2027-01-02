"""Point-of-use binding of Metal using-declarations for helpers named like enums."""

import pytest

from crosstl.backend.Metal.MetalLexer import MetalLexer
from crosstl.backend.Metal.MetalParser import MetalParser
from tests.kernel_value_helpers import kernel_values


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_inner_using_declarations_hide_the_enum_only_in_their_block(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
enum class Word : ushort { item = 7 };
namespace a { inline uint Word(uint x) { return x + 3u; } }
namespace b { inline uint Word(uint x) { return x + 11u; } }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = uint(Word(x));
    {
        using a::Word;
        out[1] = Word(x++);
        out[2] = uint(::Word(x));
        {
            using b::Word;
            out[3] = Word(x);
        }
        out[4] = Word(x);
    }
    out[5] = uint(Word(x));
    out[6] = x;
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 8), ("I", [70003])], 1
    )
    assert result == [4467, 70006, 4468, 70015, 70007, 4468, 70004, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_later_namespaces_and_overloads_leave_a_using_declaration_alone(
    tmp_path, target
):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace a { enum class Word : ushort { item = 7 }; }
namespace z { inline uint Word(float x) { return 9u; } }
namespace n {
    using z::Word;
    namespace z { inline uint Word(uint x) { return x + 11u; } }
    inline uint call(uint x) { return Word(x); }
}
namespace z { inline uint Word(uint x) { return x + 3u; } }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = n::call(in[0]);
    out[1] = n::Word(in[0]);
    out[2] = z::Word(in[0]);
    out[3] = uint(a::Word(in[0]));
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 5), ("I", [70003])], 1
    )
    assert result == [9, 9, 70006, 4467, 42]
    assert inputs == [70003]


def test_type_imports_keep_their_spelling():
    source = "namespace a { namespace ns { using word = uint; } using ns::word; }"
    ast = MetalParser(MetalLexer(source).tokenize()).parse()
    assert ast.using_declarations == [{"namespace": "a", "target": "ns::word"}]
