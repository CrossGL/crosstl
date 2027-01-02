"""A function can hide an enum name in a Metal source file."""

import pytest

from tests.kernel_value_helpers import kernel_values


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_function_hides_the_enum_from_its_first_declaration(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
enum class Word : ushort { item = 7 };
using Saved = Word;
inline uint before(uint x) { return uint(Word(x)); }
inline uint Word(float x);
inline uint middle(uint x) { return Word(x); }
inline uint Word(float x) { return 9u; }
inline uint Word(uint x) { return x + 3u; }
inline uint Word_metal_overload_1(uint x) { return x + 41u; }

kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    uint x = in[0];
    out[0] = before(x);
    out[1] = middle(x);
    out[2] = uint(Saved(x));
    out[3] = Word_metal_overload_1(x);
    out[4] = uint(Word::item);
    out[5] = ::Word(x++);
    out[6] = x;
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 8), ("I", [70003])], 1
    )
    assert result == [4467, 9, 4467, 70044, 7, 70006, 70004, 42]
    assert inputs == [70003]


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_the_nearer_enum_hides_an_outer_function(tmp_path, target):
    source = """
#include <metal_stdlib>
using namespace metal;
inline uint Word(uint x) { return x + 11u; }
namespace n {
    enum Word : ushort { item = 7 };
    inline uint before(uint x) { return uint(Word(x)); }
    inline uint Word(uint x) { return x + 3u; }
    inline uint outer(uint x) { return ::Word(x); }
}
kernel void probe(device uint* out [[buffer(0)]], const device uint* in [[buffer(1)]]) {
    out[0] = n::before(in[0]);
    out[1] = n::Word(in[0]);
    out[2] = n::outer(in[0]);
}
"""
    result, inputs = kernel_values(
        tmp_path, source, target, [("I", [42] * 4), ("I", [70003])], 1
    )
    assert result == [4467, 70006, 70014, 42]
    assert inputs == [70003]
