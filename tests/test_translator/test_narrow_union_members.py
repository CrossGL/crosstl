"""Narrow-integer legalization leaves the members of a ``@union_layout`` struct at their declared width.

A union member overlaps the other members' bytes, so widening ``u8vec4[2]`` to ``ivec4[2]`` would make the union
32 bytes instead of 8 and move every byte lane. The same holds for a ``u16vec2[2]`` 16-bit lane view: widening it to
``ivec2[2]`` would move every lane.
"""

import pytest

from crosstl.translator import ast as A
from crosstl.translator.semantics import legalize_narrow_integers
from crosstl.translator.semantics.narrow import NARROW_TARGETS, narrow_of
from crosstl.translator.source_registry import SOURCE_REGISTRY, register_default_sources
from tests.test_translator.test_memory_views import TARGETS as RUN_TARGETS
from tests.test_translator.test_memory_views import _results

TARGETS = sorted(NARROW_TARGETS)

CGL_UNION = """shader s {
    @union_layout(8, 8, little_endian, metal)
    struct Bits {
        @union_member_layout(0, 8, 8) uvec2 words;
        @union_member_layout(0, 8, 4) u8vec4[2] bytes;
    }
    struct Plain {
        u8vec4 lanes;
    }
    compute {
        void main() {
            Bits b;
            Plain p;
            b.words = uvec2(1u, 2u);
            p.lanes = u8vec4(1, 2, 3, 4);
        }
    }
}
"""

METAL_UNION = """#include <metal_stdlib>
using namespace metal;
union Bits {{ uint2 words; uchar4 bytes[2]; }};
kernel void k(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {{
    Bits b;
    b.words = uint2(id, id + 1u);
    out[id] = {value};
}}
"""

METAL_U16_UNION = """#include <metal_stdlib>
using namespace metal;
union Bits {{ uint2 words; ushort2 halves[2]; }};
kernel void k(device uint* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {{
    Bits b;
    b.words = uint2(id, id + 1u);
    out[id] = {value};
}}
"""


def members(ast, name):
    struct = next(s for s in ast.structs if s.name == name)
    return {member.name: member.member_type for member in struct.members}


def element(type_node):
    return type_node.element_type if isinstance(type_node, A.ArrayType) else type_node


@pytest.mark.parametrize("target", TARGETS)
def test_union_members_keep_their_width_and_struct_members_widen(target):
    register_default_sources()
    ast = SOURCE_REGISTRY.get("cgl").parse(CGL_UNION)
    assert legalize_narrow_integers(ast, "metal", target) is True

    union = members(ast, "Bits")
    assert isinstance(union["bytes"], A.ArrayType)
    lanes = narrow_of(element(union["bytes"]))
    assert (lanes.kind, lanes.bits, lanes.lanes) == ("u", 8, 4)
    assert narrow_of(members(ast, "Plain")["lanes"]) is None


VIEWS = [
    (METAL_UNION, "b.words.y + b.words.x"),
    (METAL_UNION, "uint(b.bytes[1].x) + b.words.x"),
    (METAL_U16_UNION, "uint(b.halves[1].x) + b.words.x"),
]


@pytest.mark.parametrize("union, value", VIEWS, ids=["unused", "bytes", "halves"])
@pytest.mark.parametrize("target", RUN_TARGETS)
def test_a_view_reads_its_bytes_of_the_words(tmp_path, target, union, value):
    if target == "glsl" and union is METAL_U16_UNION:
        pytest.skip("GLSL output refuses a union with a view of 16-bit vectors")
    # With two words at first, element 1 of a view starts at the second: a widened view would start elsewhere.
    source = union.format(value=value).replace("id + 1u", "id + 0x10203u")
    second = {"b.words.y": 0x10203, "b.bytes[1]": 0x03, "b.halves[1]": 0x0203}
    expected = next(word for text, word in second.items() if text in value)
    (words,) = _results(tmp_path, target, source, ".metal", [[7]])
    assert words == [expected]
