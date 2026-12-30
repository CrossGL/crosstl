"""Numbers stored in a member of another type of a GLSL buffer block keep their value.

HLSL and Slang output stores a block's member as the bits that ``asuint`` gives, which are those of the value's own type.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { int a[]; };
struct Pair { float f; vec2 g; };
layout(std430, binding = 1) buffer O { float o[20]; vec2 v[2]; Pair p; mat2 m; };
void main() {
  ivec2 V = ivec2(a[0], a[1]); int I = a[2]; uint U = uint(a[3]); vec2 F = vec2(V) * 0.5;
  o[0] = I; o[1] = 3; o[2] = U; o[3] = V.y; o[4] = -I; o[5] = I >> 1; o[6] = abs(V).x; o[7] = abs(V)[1];
  o[8] = min(V, 4).x; o[9] = bitCount(U); o[10] = I > 3 ? 1 : 2; o[11] = a.length();
  o[12] = 2.5; o[12] += I; o[13] = 1.0; o[13] *= V.y;
  o[14] = sign(F.x); o[15] = sign(F).x / 2; o[16] = sign(V).x; o[17] = max(sign(F.x), sign(F.y)) / 4;
  o[18] = floor(F.x); o[19] = bitfieldInsert(I, 5, 1, 3);
  v[0] = V; v[1] = ivec2(3, 4); v[1].x = I; v[1][1] = U;
  p.f = I; p.g = V;
  m[0] = V; m[1][0] = I; m[1].y = 3;
}
"""
INPUTS = [-7, 9, -20000, 5]
EXPECTED = [
    -20000,
    3,
    5,
    9,
    20000,
    -10000,
    7,
    9,
    -7,
    2,
    2,
    4,
    -19997.5,
    9,
    -1,
    -0.5,
    -1,
    0.25,
    -4,
    -19990,
]
EXPECTED += [-7, 9, -20000, 5, -20000, None, -7, 9, -7, 9, -20000, 3]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_an_integer_becomes_the_number_of_a_float_member(tmp_path, target):
    buffers = [("i", INPUTS), ("f", [0.0] * len(EXPECTED))]
    result = kernel_values(
        tmp_path,
        SOURCE,
        target,
        buffers,
        1,
        suffix=".comp",
        dx_layout=target == "directx",
    )[1]
    assert [
        None if number is None else value for number, value in zip(EXPECTED, result)
    ] == EXPECTED


CROSSGL = """shader stores {
  struct Block { int whole[4]; float part[4]; };
  Block block @glsl_buffer_block(std430) @binding(1);
  compute { layout(local_size_x = 1) in;
    void main() { float f = block.part[0]; block.whole[0] = f; block.whole[1] += f; block.part[1] = sign(f) / 2; } }
}
"""


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_a_float_becomes_the_number_of_an_integer_member(tmp_path, target):
    path = tmp_path / "stores.cgl"
    path.write_text(CROSSGL)
    code = "".join(crosstl.translate(str(path), target, format_output=False).split())
    assert "Store(0,asuint(int(f)))" in code
    # Slang output spells out the conversion to the common type.
    assert re.search(
        r"Store\(4,asuint\(int\((float)?\(+asint\(block.Load\(4\)\)+\+f\)+;", code
    )
    assert "float(sign(f))/2" in code


@pytest.mark.parametrize("target", ["directx", "slang"])
def test_the_result_of_sign_is_converted_where_its_type_matters(tmp_path, target):
    path = tmp_path / "signs.comp"
    path.write_text("""#version 450
layout(std430, binding = 1) buffer O { float o[]; };
float twice(float x) { return sign(x); }
void main() { float x = o[0]; float s = sign(x); s = sign(x); vec2 v = vec2(sign(x), 1.0); int i = int(x);
  o[1] = sign(x) * 0.5 + s + v.x; o[2] = twice(sign(x)); i = sign(i) / 2; o[3] = float(i); }
""")
    code = crosstl.translate(str(path), target, format_output=False)
    # Only the argument of ``twice``, which could have an overload for ``int``, needs a conversion.
    assert code.count("sign(") == 7
    assert code.count("float(sign(") == 1
