"""Every name HLSL has for a number, vector or matrix type gives the type that DXC reads."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

TARGETS = ("directx", "vulkan", "opengl", "wgsl", "slang")

# Every name with a value that holds 3 in each component, doubled by a function of the type.
VECTORS = (
    "dword2",
    "dword4",
    "float32_t3",
    "int32_t2",
    "uint32_t4",
    "unsigned int3",
    "unsigned dword2",
    "vector<unsigned int, 2>",
    "float1",
    "int1",
    "uint1",
    "vector<float, 1>",
    "vector<int, 1>",
)
MATRICES = (
    "dword3x2",
    "float32_t4x4",
    "float32_t3x2",
    "int32_t2x2",
    "uint32_t3x3",
    "unsigned int2x3",
    "matrix<int, 2, 2>",
    "matrix<uint, 2, 3>",
    "matrix<unsigned int, 3, 2>",
    "matrix<float32_t, 2, 3>",
)


def _program(names):
    functions = [
        f"typedef {name} T{index};\n"
        f"{name} twice{index}({name} value) {{ return value + value; }}\n"
        for index, name in enumerate(names)
    ]
    lines = []
    for index, name in enumerate(names):
        shape = re.search(r"([1-4])x([1-4])$|([1-4]), ([1-4])>$", name)
        rows, columns = (
            [int(size) for size in shape.groups() if size] if shape else [0, 0]
        )
        last = f"[{rows - 1}][{columns - 1}]" if shape else "[0]"
        lines += [
            f"  T{index} value{index} = twice{index}(({name})n[0]);\n",
            f"  o[{index}] = (uint)value{index}{last};\n",
        ]
    return (
        "RWStructuredBuffer<uint> o : register(u0);\n"
        "RWStructuredBuffer<uint> n : register(u1);\n"
        + "".join(functions)
        + "[numthreads(1, 1, 1)] void main() {\n"
        + "".join(lines)
        + "}\n"
    )


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("names", [VECTORS, MATRICES], ids=["vectors", "matrices"])
def test_every_name_of_a_number_type_gives_its_type(tmp_path, names, target):
    result = kernel_values(
        tmp_path,
        _program(names),
        target,
        [("I", [0] * len(names)), ("I", [3])],
        1,
        suffix=".hlsl",
    )[0]
    assert dict(zip(names, result)) == dict.fromkeys(names, 6)


TWO_WORDS = """
RWStructuredBuffer<uint> o : register(u0);
RWByteAddressBuffer bytes : register(u1);
struct Item { unsigned int3 v; unsigned int k[2]; unsigned int low : 4; unsigned int high : 28; };
template <typename U> U twice(U x) { return x + x; }
unsigned int3 turned(unsigned int3 v, out unsigned int2 rest) { rest = v.xy; return v.zyx; }
unsigned int chosen(const unsigned int x = 4) { return x; }
[numthreads(1, 1, 1)]
void main() {
    int i = -5;
    unsigned int2 rest;
    unsigned int3 r = turned(uint3(1, 2, 3), rest);
    o[0] = r.x * 100 + r.y * 10 + rest.y;
    unsigned int64_t big = (unsigned int64_t)1 << 33;
    o[1] = (uint)(big >> 32);
    o[2] = ((unsigned int3)i).x / 2;
    bytes.Store<unsigned int>(0, 77u);
    o[3] = bytes.Load<unsigned int>(0);
    vector<unsigned int64_t, 2> pair = 7;
    o[4] = (uint)pair.y;
    int unsigned after = 0xffffffff;
    o[5] = after / 2;
    o[6] = twice<unsigned int3>(uint3(1, 2, 3)).z;
    o[7] = chosen();
    Item item = (Item)0;
    item.v = 5;
    item.k[1] = 2;
    item.low = 15;
    o[8] = item.v.x + item.k[1] + item.low;
    unsigned int2x2 m = {1, 2, 3, 4};
    o[9] = m[1][0];
    unsigned int list[sizeof(unsigned int2)];
    list[7] = 9;
    o[10] = list[7];
    o[11] = sizeof(unsigned int3);
    unsigned int32_t sized = 6;
    o[12] = sized;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_unsigned_may_stand_beside_every_integer_type(tmp_path, target):
    values = [("I", [0] * 13), ("I", [0])]
    result = kernel_values(tmp_path, TWO_WORDS, target, values, 1, suffix=".hlsl")
    # What DXC computes.
    expected = [322, 2, 2147483645, 77, 7, 2147483647, 6, 4, 22, 3, 9, 12, 6]
    assert result == [expected, [77]]


ONE_COMPONENT = """
RWStructuredBuffer<float> o : register(u0);
struct Light { float1 range; vector<int, 1> kinds[2]; };
float1 half_of(float1 v) { v[0] *= 0.5; return v; }
[numthreads(1, 1, 1)]
void main() {
    Light light;
    light.range[0] = 3.0;
    light.range.x += 1.0;
    light.kinds[0][0] = 5;
    light.kinds[1][0] = 7;
    o[0] = half_of(light.range)[0];
    o[1] = light.kinds[1][0] - light.kinds[0].x;
    o[2] = (light.range + 1.0)[0];
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_the_component_of_a_one_component_vector(tmp_path, target):
    values = kernel_values(
        tmp_path, ONE_COMPONENT, target, [("f", [0.0] * 3)], 1, suffix=".hlsl"
    )
    assert values == [[2.0, 2.0, 5.0]]


@pytest.mark.parametrize("target", TARGETS)
def test_a_program_may_define_such_a_name_itself(tmp_path, target):
    source = """
    typedef uint2 uint32_t2;
    typedef float2x2 float32_t2x2;
    RWStructuredBuffer<uint> o : register(u0);
    [numthreads(1, 1, 1)] void main() {
        uint32_t2 a = 3;
        float32_t2x2 m = {1.0, 2.0, 3.0, 4.0};
        o[0] = a.y + (uint)m[1][0];
    }
    """
    assert kernel_values(tmp_path, source, target, [("I", [0])], 1, suffix=".hlsl") == [
        [6]
    ]


@pytest.mark.parametrize(
    "name",
    ["int16_t2x2", "uint64_t3x2", "min16int2x2", "matrix<int16_t, 2, 2>"],
)
@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_integer_matrices_of_other_widths_are_refused(tmp_path, name, target):
    source = tmp_path / "shader.hlsl"
    source.write_text(
        "RWStructuredBuffer<uint> o : register(u0);\n"
        f"[numthreads(1, 1, 1)] void main() {{ {name} m = ({name})1; o[0] = (uint)m[1][1]; }}\n"
    )
    with pytest.raises(ValueError, match="integer matrices hold 32-bit numbers only"):
        crosstl.translate(str(source), backend=target, format_output=False)
