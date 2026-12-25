"""GLSL's bit casts between 64-bit integers, doubles and pairs of 32-bit integers in the other languages."""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

SOURCE = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { uint o[]; };
void main() {
    uint64_t l = packUint2x32(uvec2(o[0], o[1]));
    int64_t s = packInt2x32(ivec2(o[2], -5));
    uvec2 a = unpackUint2x32(l + 3ul);
    ivec2 b = unpackInt2x32(s - 1l);
    o[3] = a.x; o[4] = a.y; o[5] = uint(b.x); o[6] = uint(b.y);
    double d = uint64BitsToDouble(doubleBitsToUint64(2.5lf));
    o[7] = uint(d * 4.0lf);
    o[8] = uint(doubleBitsToInt64(1.0lf) >> 52);
    o[9] = uint(int64BitsToDouble(0x4010000000000000l));
}
"""


@pytest.mark.parametrize("target", ["vulkan", "slang"])
def test_bit_casts_of_64_bit_values(tmp_path, target):
    found = _results(tmp_path, target, SOURCE, ".comp", [[0xFFFFFFFE, 7] + [0] * 14])
    values = [value & 0xFFFFFFFF for value in found[0][3:10]]
    assert values == [1, 8, 0xFFFFFFFF, 0xFFFFFFFA, 10, 1023, 4]


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_cuda_takes_the_words_of_a_double_from_its_bits(tmp_path, target):
    path = tmp_path / "words.comp"
    path.write_text("""#version 450
layout(std430, binding = 0) buffer O { double o[]; };
layout(std430, binding = 1) buffer U { uint u[]; };
void main() {
    o[2] = packDouble2x32(uvec2(u[0], u[1]));
    u[3] = unpackDouble2x32(o[3]).y;
}
""")
    text = crosstl.translate(str(path), backend=target, format_output=False)
    assert "__longlong_as_double(" in text and "__double_as_longlong(" in text
    assert "= cgl_rule_builtin_packDouble2x32(" in text
