"""``float32_t``, ``i32vec2`` and the other sized names of types that CrossGL knows by a shorter one."""

import struct

import pytest

import crosstl
from crosstl.translator.semantics import AmbiguousMatrixSpellingError
from tests.kernel_value_helpers import kernel_values
from tests.test_translator.test_memory_views import _results

SOURCE = """#version 460
#extension GL_EXT_shader_explicit_arithmetic_types : enable
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer O { float32_t outp[]; };
layout(std430, binding = 1) readonly buffer I { i32vec2 pairs[]; } values;
layout(std430, binding = 2) readonly buffer H { float16_t halves[]; } narrow;
float32_t total(f32vec3 v) { return v.x + v.y + v.z; }
void main() {
    int32_t first = values.pairs[1].x;
    uint32_t second = uint32_t(values.pairs[1].y);
    f32mat2 m = f32mat2(1.0, 2.0, 3.0, 4.0);
    u32vec2 w = u32vec2(second, 2u);
    outp[0] = float32_t(first) + float32_t(w.x * w.y);
    outp[1] = total(f32vec3(m * f32vec2(1.0, 1.0), 0.5));
    outp[2] = float32_t(narrow.halves[0]);
}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl", "slang"])
def test_sized_names_are_the_usual_types(tmp_path, target):
    # WGSL reads a buffer of halves as floats, which its manifest tells the host.
    half = struct.unpack("<I", struct.pack("<f", 1.5))[0]
    if target in ("directx", "slang"):
        half = 0x3E00
    buffers = [[0] * 4, [1, 2, 2**32 - 3, 5], [half] * 4]
    outp, _, _ = _results(tmp_path, target, SOURCE, ".comp", buffers)
    values = struct.unpack("<4f", struct.pack("<4I", *outp))
    assert values[:3] == (7.0, 10.5, 1.5)


# Names of CrossGL sources, as HLSL, C and GLSL's extensions have them.
VECTORS = (
    "float16_t2 float16_t3 float32_t3 int8_t2 uint8_t4 int16_t3 uint16_t2 int32_t2 int32_t4 uint32_t3 int64_t2 "
    "uint64_t4 char2 uchar4 short3 ushort2 long2 ulong3 vector<float,3> vector<uint16_t,2> vector<half,4>"
).split()
MATRICES = (
    "float16_t2x2 float32_t2x2 float32_t4x4 half2x2 int32_t2x3 uint32_t3x3".split()
)


def _program(names, component):
    functions = "".join(
        f"{name} twice{index}({name} v) {{ return v + v; }}\n"
        for index, name in enumerate(names)
    )
    statements = "".join(
        f"        {name} v{index} = {name}({'float(n[0])' if component == '[1][1]' else 'n[0]'});\n"
        f"        o[{index}] = uint(twice{index}(v{index}){component});\n"
        for index, name in enumerate(names)
    )
    return f"""
shader names {{
    RWStructuredBuffer<uint> o @binding(0);
    RWStructuredBuffer<uint> n @binding(1);
    {functions}
    compute {{
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main() {{
{statements}        }}
    }}
}}
"""


@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "wgsl", "slang"])
@pytest.mark.parametrize("names,component", [(VECTORS, "[1]"), (MATRICES, "[1][1]")])
def test_crossgl_has_the_names_of_other_languages(tmp_path, names, component, target):
    result = kernel_values(
        tmp_path,
        _program(names, component),
        target,
        [("I", [0] * len(names)), ("I", [3])],
        1,
        suffix=".cgl",
    )[0]
    assert dict(zip(names, result)) == dict.fromkeys(names, 6)


@pytest.mark.parametrize("name", ["double2x2", "float64_t3", "vector<double, 2>"])
@pytest.mark.parametrize("target", ["vulkan", "opengl", "directx", "slang"])
def test_doubles_have_these_names_too(tmp_path, name, target):
    component = "[1][1]" if "x" in name else "[1]"
    buffers = [("I", [0]), ("I", [3])]
    source = _program([name], component).replace("(n[0])", "(double(n[0]))")
    assert kernel_values(tmp_path, source, target, buffers, 1, suffix=".cgl")[0][0] == 6


@pytest.mark.parametrize("name", ["half2x3", "float16_t4x2", "float32_t3x4"])
@pytest.mark.parametrize("target", ["metal", "directx", "vulkan", "wgsl"])
def test_a_matrix_name_of_two_shapes_is_refused(tmp_path, name, target):
    source = tmp_path / "names.cgl"
    source.write_text(_program([name], "[1][1]"))
    with pytest.raises(AmbiguousMatrixSpellingError, match="has no single shape"):
        crosstl.translate(str(source), backend=target, format_output=False)
