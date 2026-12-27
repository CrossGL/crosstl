"""Constants of HLSL that take a register for each component, and arrays among ``$Globals``."""

import re

import pytest

from crosstl.translator.refusals import DirectXSourceRefusal
from tests.test_translator.test_memory_views import _translate

MEMBERS = """float1x3 wide; float3x1 tall; row_major float2x1 split; row_major float1x2 pair; float last;"""
BODY = """RWStructuredBuffer<float> o;
[numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) {
    o[0] = wide[0][i.x % 3] + tall[1][0] + wide._m02;
    float1x3 twice = wide * 2;
    o[1] = twice[0][1] + mul(wide, tall)[0][0];
    o[2] = split[1][0] * pair[0][1] + last;
    { float wide = 2; o[3] = wide; }
}"""


def _offsets(code):
    """The offsets of the members of the block with five of them."""
    offsets = {}
    for block, value in re.findall(r"OpMemberDecorate (%\w+) \d+ Offset (\d+)", code):
        offsets.setdefault(block, []).append(int(value))
    return next(values for values in offsets.values() if len(values) == 5)


def test_a_one_row_matrix_takes_a_register_for_each_column(tmp_path):
    # DXC's reflection of the same block.
    source = f"cbuffer Block {{ {MEMBERS} }};\n{BODY}"
    code = _translate(tmp_path, source, "vulkan", ".hlsl")
    assert _offsets(code) == [0, 36, 48, 68, 76]


def test_a_loose_one_row_matrix_takes_a_register_for_each_column(tmp_path):
    code = _translate(tmp_path, f"{MEMBERS}\n{BODY}", "vulkan", ".hlsl")
    assert _offsets(code) == [0, 36, 48, 68, 76]


def test_the_value_of_such_a_matrix_is_a_vector(tmp_path):
    source = f"cbuffer Block {{ {MEMBERS} }};\n{BODY}"
    code = _translate(tmp_path, source, "cgl", ".hlsl")
    assert "float wide[3];" in code and "vec2 pair;" in code
    assert "wide[i.x % 3]" in code
    assert "vec3 twice = vec3(wide[0], wide[1], wide[2]) * 2;" in code
    assert "float wide = 2;" in code and "o[3] = wide;" in code


def test_a_structure_in_a_constant_buffer_has_such_members(tmp_path):
    source = """struct Held { float1x3 inner; float after; }; cbuffer Block { Held held; float last; };
    RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main() {
        Held copy = held;
        o[0] = held.inner._m01 + copy.inner[0][2] + copy.after + last;
    }"""
    code = _translate(tmp_path, source, "cgl", ".hlsl")
    assert "float inner[3];" in code
    assert "vec3(held.inner[0], held.inner[1], held.inner[2]).y" in code
    assembly = _translate(tmp_path, source, "vulkan", ".hlsl")
    # DXC puts the member behind the matrix at byte 36 and the one behind the structure at 40.
    offsets = re.findall(r"OpMemberDecorate %\w+ 1 Offset (\d+)", assembly)
    assert sorted(offsets) == ["36", "40"]


@pytest.mark.parametrize(
    "globals_, statement",
    [
        ("cbuffer Block { float1x3 many[2]; };", ""),
        ("struct S { float1x3 m; }; cbuffer B { S s; }; StructuredBuffer<S> t;", ""),
        ("struct S { float1x3 m; }; cbuffer B { S s; };", "S c = s; c.m = 1;"),
    ],
)
def test_places_that_crossgl_cannot_give_are_refused(tmp_path, globals_, statement):
    source = f"""{globals_} RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main() {{ {statement} o[0] = 1; }}"""
    with pytest.raises(DirectXSourceRefusal, match="register"):
        _translate(tmp_path, source, "vulkan", ".hlsl")


def test_a_storage_buffer_keeps_such_a_matrix_as_a_vector(tmp_path):
    source = """struct S { float1x3 m; float b; }; StructuredBuffer<S> s; RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main() { o[0] = s[0].m[0][1] + s[0].b; }"""
    code = _translate(tmp_path, source, "cgl", ".hlsl")
    assert "vec3 m;" in code


def test_metal_places_loose_constants_behind_the_last_element_of_an_array(tmp_path):
    source = """float a[3]; float z; float3 b[2]; float q; RWStructuredBuffer<float> o;
    [numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID) { o[0] = a[i.x % 3] + z + b[1].y + q; }"""
    loose = _translate(tmp_path, source, "metal", ".hlsl")
    # z is at byte 36 and q at 76: an array ends with its last element.
    assert "float4 a[3]" not in loose
    assert "char _pad2[8];" in loose
    block = _translate(
        tmp_path,
        "cbuffer Block { float a[3]; float z; float3 b[2]; float q; };"
        + source.split("float q;")[1],
        "metal",
        ".hlsl",
    )

    def members(code, name):
        return re.search(rf"struct {name} \{{(.*?)\}};", code, re.S)[1].split()

    assert members(loose, "HlslProgramConstants") == members(block, "Block")
