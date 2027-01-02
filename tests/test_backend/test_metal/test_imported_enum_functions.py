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


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_imported_helpers_keep_the_overloads_visible_at_each_step(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace values { enum class Word : ushort { item = 7 }; }
namespace src { inline uint Word(float x) { return 9u; } }
namespace bridge { using src::Word; }
namespace relay { using bridge::Word; }
namespace src { inline uint Word(uint x) { return x + 3u; } }
namespace first { using src::Word; using bridge::Word; }
namespace last { using bridge::Word; using src::Word; }
namespace other { inline uint Word(uint x) { return x + 11u; } }
namespace both { using relay::Word; using other::Word; }
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = relay::Word(x);
    out[1] = first::Word(x);
    out[2] = last::Word(x);
    out[3] = both::Word(1.5f);
    out[4] = both::Word(x);
    {
        using relay::Word;
        out[5] = Word(x++);
    }
    out[6] = uint(values::Word(x));
    out[7] = x;
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 9), ("I", [70003])], 1
    )
    assert result == [9, 70006, 70006, 9, 70014, 9, 4468, 70004, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_qualified_calls_follow_visible_directives_until_a_member_hides_them(
    tmp_path, target
):
    source = """
#include <metal_stdlib>
using namespace metal;
namespace src { inline uint Word(uint x) { return x + 3u; } }
namespace cycle {}
namespace bridge { using namespace cycle; using namespace src; }
namespace cycle { using namespace bridge; }
namespace through { using bridge::Word; }
namespace values {
    using namespace src;
    enum class Word : ushort { item = 7 };
}

namespace original { inline uint Word(float x) { return 9u; } }
namespace live { using namespace original; }
namespace early { using live::Word; }
namespace live { inline uint Word(uint x) { return x + 11u; } }
namespace both { using early::Word; using live::Word; }

kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = 70003u;
    out[0] = bridge::Word(x);
    out[1] = ::cycle::Word(in[0]);
    out[2] = through::Word(x++);
    out[3] = uint(values::Word(x));
    out[4] = early::Word(x);
    out[5] = live::Word(x);
    out[6] = both::Word(1.5f);
    out[7] = both::Word(x);
    out[8] = x;
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 10), ("I", [70003])], 1
    )
    assert result == [70006, 70006, 70006, 4468, 9, 70015, 9, 70015, 70004, 42]
    assert inputs == [70003]
