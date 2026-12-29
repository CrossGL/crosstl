"""Declarations, images and arrays of GLSL that single targets refused, wrote wrongly or gave invalid code for."""

import re

import pytest

import crosstl
from crosstl.translator.refusals import TargetRefusal
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

GRAPHICS = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv", "wgsl": "wgsl"}
GRAPHICS["slang"] = "slang"
HEAD = """#version 460
#extension GL_EXT_samplerless_texture_functions : require
#extension GL_EXT_null_initializer : require
#extension GL_EXT_integer_dot_product : require
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Out { int O[]; };
"""


def translated(tmp_path, source, target, stage="comp"):
    path = tmp_path / f"source.{stage}"
    path.write_text(source)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = GRAPHICS.get(target)
    if language is not None and validators.available(language):
        name = {"comp": "compute", "frag": "fragment", "vert": "vertex"}[stage]
        verdict = validators.validate(language, code, name)
        assert verdict.accepted, verdict.log[:800]
    return code


def values(tmp_path, source, target, count, start=0):
    (result,) = kernel_values(
        tmp_path, HEAD + source, target, [("i", [start] * count)], 1, ".comp"
    )
    return result


@pytest.mark.parametrize("target", GRAPHICS)
def test_the_size_of_an_element_of_an_array_of_textures(tmp_path, target):
    """SPIR-V output gave the array the shape of the last sampled image."""
    source = """
layout(binding = 1) uniform sampler2D s;
layout(binding = 4) uniform texture2D parts[3];
void main() { O[0] = textureSize(parts[1], 0).x + textureSize(s, 0).y + int(texelFetch(parts[2], ivec2(0), 0).x); }
"""
    if target == "wgsl":
        pytest.skip("WebGPU has no arrays of textures")
    translated(tmp_path, HEAD + source, target)


CUBES = """
layout(rgba8, binding = 1) uniform imageCube one;
layout(rgba32f, binding = 2) uniform imageCubeArray many;
layout(r32ui, binding = 3) uniform uimageCube marks;
void main() {
    ivec3 at = ivec3(gl_GlobalInvocationID);
    imageStore(one, at, imageLoad(many, at));
    imageStore(marks, at, uvec4(3));
    O[0] = imageSize(one).x + imageSize(many).z + imageSize(marks).y;
}
"""


@pytest.mark.parametrize("target", GRAPHICS)
def test_images_of_cubes(tmp_path, target):
    """HLSL and Metal have no writable cube: six layers of an array of images stand for one."""
    if target == "wgsl":
        pytest.skip("WebGPU has no storage images of cubes")
    code = translated(tmp_path, HEAD + CUBES, target)
    if target == "directx":
        assert "RWTexture2DArray<uint> marks" in code
        assert "/ 6" in code


@pytest.mark.parametrize("target", ["metal", "opencl", "mojo", "hip"])
def test_the_number_of_cubes_in_an_image(tmp_path, target):
    """The faces of all the cubes are the layers of the array."""
    code = translated(tmp_path, HEAD + CUBES, target)
    assert re.search(r"/\s*(?:\w+\()?6", code), code


PACKED_VERTEX = """#version 460
layout(location = 0) in vec4 p;
layout(location = 0) out vec2 a;
layout(location = 0, component = 2) out float b;
layout(location = 0, component = 3) out float c;
layout(location = 2, component = 1) flat out ivec2 k;
void main() { gl_Position = p; a = p.xy; a.y = 2.0; b = p.z; c = p.w; k[1] = 3; k.x = 4; }
"""
PACKED_FRAGMENT = """#version 460
layout(location = 0) out vec4 o;
layout(location = 1, component = 1) out vec2 z;
layout(location = 0) in vec2 a;
layout(location = 0, component = 2) in float b;
layout(location = 0, component = 3) in float c;
layout(location = 2, component = 1) flat in ivec2 k;
void main() { o = vec4(a.yx, b, c) * float(k[1]); z = a; z.y += 1.0; }
"""


@pytest.mark.parametrize("target", GRAPHICS)
@pytest.mark.parametrize("stage", ["vert", "frag"])
def test_values_that_share_a_location(tmp_path, target, stage):
    source = PACKED_VERTEX if stage == "vert" else PACKED_FRAGMENT
    code = translated(tmp_path, source, target, stage)
    if target in ("directx", "wgsl", "slang"):
        assert "cgl_location_0" in code


@pytest.mark.parametrize("target", GRAPHICS)
def test_arrays_of_fragment_outputs(tmp_path, target):
    source = """#version 460
layout(location = 0) out vec4 o;
layout(location = 2) out float many[2];
layout(location = 5) out ivec2 whole[2];
void main() { o = vec4(1); many[1] = 2.0; many[0] = 3.0; whole[1] = ivec2(4); whole[0] = ivec2(5); }
"""
    code = translated(tmp_path, source, target, "frag")
    if target == "directx":
        assert re.search(r"float many\[2\]\s*: SV_TARGET2", code)


def test_the_attachments_of_an_array_of_outputs_in_metal(tmp_path):
    """The elements lost their attachment numbers."""
    source = """#version 460
layout(location = 1) out vec4 many[2];
layout(location = 0) out vec4 one;
void main() { one = vec4(1); many[1] = vec4(2); many[0] = vec4(3); }
"""
    code = translated(tmp_path, source, "metal", "frag")
    for index in range(2):
        assert f"many_{index} [[color({index + 1})]]" in code


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_members_of_a_block_at_offsets_of_their_own(tmp_path, target):
    source = """
layout(std430, binding = 1) buffer Placed {
    int n; layout(offset = 20) int k; layout(align = 32) ivec3 v; layout(offset = 60) int f;
    layout(offset = 80) ivec2 tail[];
} placed;
void main() {
    int i = int(gl_LocalInvocationIndex);
    if (i == 0) { placed.k = 7; placed.v = ivec3(1, 2, 3); placed.f = 4; }
    placed.tail[i] = ivec2(i, placed.n);
    O[i] = i;
}
"""
    buffers = [("i", [0] * 4), ("i", [9] * 28)]
    out, placed = kernel_values(tmp_path, HEAD + source, target, buffers, 1, ".comp")
    expected = [9] * 28
    expected[5], expected[8:11], expected[15] = 7, [1, 2, 3], 4
    expected[20:28] = [0, 9, 1, 9, 2, 9, 3, 9]
    assert (out, placed) == ([0, 1, 2, 3], expected)


CALLS = """
struct S { int a; int b[2]; };
int count = 0;
int[2] two(int x) { return int[2](x, x + 1); }
int[2] sum(int x) { int r[2] = two(x); for (int i = 0; i < 3; i++) r[i & 1] += i; return r; }
int[2] counted(int x) { count += x; return int[2](count, x); }
S make(int x) { S s; s.a = x; s.b = sum(x); return s; }
S raise(int x) { count += x; return S(count, two(x)); }
void main() {
    int i = int(gl_GlobalInvocationID.x);
    int c[2] = sum(1);
    int z[2] = i > 1 ? c : sum(i);
    S s = S(i, counted(3));
    bool e = i < 3 && make(i) == S(i, z);
    bool f = raise(2) == S(5, int[2](2, 3));
    O[i * 8 + 7] = counted(1) == int[](6, 1) ? 77 : -1;
    O[i * 8] = z[0]; O[i * 8 + 1] = z[1]; O[i * 8 + 2] = s.b[0]; O[i * 8 + 3] = s.b[1];
    O[i * 8 + 4] = int(e); O[i * 8 + 5] = int(f); O[i * 8 + 6] = count;
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_arrays_that_calls_return(tmp_path, target):
    """A call is an operand of ``==`` and a member of a structure; it runs once, in its place."""
    result = values(tmp_path, CALLS, target, 32)
    assert [result[at : at + 8] for at in range(0, 32, 8)] == [
        [2, 2, 3, 3, 1, 1, 6, 77],
        [3, 3, 3, 3, 1, 1, 6, 77],
        [3, 3, 3, 3, 0, 1, 6, 77],
        [3, 3, 3, 3, 0, 1, 6, 77],
    ]


def test_a_call_keeps_its_place_in_metal(tmp_path):
    code = translated(tmp_path, HEAD + CALLS, "metal")
    assert code.count("counted(") >= 3
    assert re.search(r"cgl_result_\d+\[2\]", code) or "array<int, 2>" in code


@pytest.mark.parametrize("target", ["directx", "metal", "vulkan", "wgsl", "slang"])
def test_a_call_after_a_read_that_it_changes_is_refused(tmp_path, target):
    source = """
struct S { int a[2]; };
int count = 0;
S step_on() { count += 1; return S(int[2](count, 1)); }
void main() { O[0] = int(O[1] == 0 && step_on() == S(int[2](1, 1))) + count; }
"""
    with pytest.raises((ValueError, TargetRefusal), match="side effects"):
        translated(tmp_path, HEAD + source, target)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_comparisons_with_a_constructed_array(tmp_path, target):
    source = """
const int K[2] = int[](5, 6);
void main() {
    int i = int(gl_GlobalInvocationID.x) & 1;
    int c[2]; c[0] = 2; c[1] = 3;
    ivec2 m[2][2] = ivec2[2][2](ivec2[2](ivec2(1), ivec2(2)), ivec2[2](ivec2(3), ivec2(4)));
    int z[2] = i > 0 ? c : int[2](7, 8);
    O[0] = int(c == int[2](2, 3));
    O[1] = int(int[](2, 4) == c);
    O[2] = int(c != K);
    O[3] = int(m == ivec2[2][2](ivec2[2](ivec2(1), ivec2(2)), ivec2[](ivec2(3), ivec2(4))));
    O[4 + i] = z[1];
}
"""
    assert values(tmp_path, source, target, 6) == [1, 0, 1, 1, 8, 3]


ZEROED = """
struct S { int a; vec3 b; ivec2 c[2]; };
shared S one = { };
shared int n = { };
shared uint table[3][5] = { };
shared S many[2] = { };
int seen(int i) { return one.a + n + int(table[i % 3][i]) + many[1].c[1].y + int(one.b.z); }
void main() {
    int i = int(gl_LocalInvocationIndex);
    int before = seen(i);
    barrier();
    atomicAdd(n, i + 1);
    one.c[i & 1][i >> 1] = i;
    table[2][i] = uint(i);
    many[i & 1].a = 1;
    barrier();
    O[i * 4] = before;
    O[i * 4 + 1] = n;
    O[i * 4 + 2] = one.c[i & 1][i >> 1] + int(table[2][(i + 1) % 4]);
    O[i * 4 + 3] = many[1].a + many[0].c[0].x + int(table[0][4]);
}
"""


@pytest.mark.parametrize("target", [t for t in VALUE_TARGETS if t != "rust"])
def test_shared_variables_that_start_as_zero(tmp_path, target):
    result = values(tmp_path, ZEROED, target, 16, start=9)
    assert result == [0, 10, 1, 1, 0, 10, 3, 1, 0, 10, 5, 1, 0, 10, 3, 1]


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl"])
def test_shared_variables_stay_shared(tmp_path, target):
    """Metal output held such a variable in the constant address space."""
    code = translated(tmp_path, HEAD + ZEROED, target)
    space = {"metal": "threadgroup", "opencl": "__?local"}.get(target, "__shared__")
    assert re.search(rf"{space} S one;", code), code


@pytest.mark.parametrize("target", GRAPHICS)
def test_offsets_from_a_constant_array(tmp_path, target):
    source = """
layout(binding = 1) uniform sampler2D s;
const int K = 2;
const ivec2 four[4] = ivec2[](ivec2(0), ivec2(1, 0), ivec2(0, 1), ivec2(K));
const ivec2 nested[2][2] = ivec2[2][2](ivec2[2](ivec2(0), ivec2(1)), ivec2[2](ivec2(2), ivec2(3)));
void main() {
    vec4 sum = textureGatherOffsets(s, vec2(0.5), four, 1);
    sum += textureLodOffset(s, vec2(0.5), 0.0, four[3]) + textureLodOffset(s, vec2(0.5), 0.0, nested[1][0]);
    O[0] = int(sum.x);
}
"""
    translated(tmp_path, HEAD + source, target)


@pytest.mark.parametrize("target", [*GRAPHICS, "metal"])
def test_a_function_for_depth_and_colour_textures(tmp_path, target):
    """Two parameters that take both kinds need up to four copies where the types differ."""
    source = """
layout(binding = 1) uniform texture2D map;
layout(binding = 2) uniform sampler s;
layout(binding = 3) uniform samplerShadow c;
layout(binding = 4) uniform texture2D pic;
layout(binding = 5) uniform texture2DArray maps;
layout(binding = 6) uniform texture2DArray pics;
vec4 f(texture2D t, sampler q, vec2 u) { return textureLod(sampler2D(t, q), u, 0.0); }
vec4 blur(texture2D t, texture2D w, vec2 u) { return f(t, s, u) + f(t, s, u + 0.1) * f(w, s, u).x; }
float layered(texture2DArray t, float n) { return textureLod(sampler2DArray(t, s), vec3(0.5, 0.5, n), 0.0).x; }
void main() {
    vec2 u = vec2(0.5);
    float sum = blur(map, pic, u).x + blur(pic, map, u).y + blur(map, map, u).z + blur(pic, pic, u).w;
    sum += textureLod(sampler2DShadow(map, c), vec3(u, 0.5), 0.0) + layered(maps, 1.0) + layered(pics, 0.0);
    sum += texture(sampler2DArrayShadow(maps, c), vec4(u, 1.0, 0.5));
    O[0] = int(sum);
}
"""
    code = translated(tmp_path, HEAD + source, target)
    copies = len(re.findall(r"\w+ blur\w*\([^;]*\{", code))
    if target == "metal":
        assert copies == 4
        assert "float4 f_depth(depth2d<float> t, sampler q, float2 u)" in code
    if target in ("directx", "vulkan", "slang"):
        assert copies <= 1


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_saturating_dot_products_of_words(tmp_path, target):
    source = """
void main() {
    int i = O[0];
    uint u = uint(i);
    O[1] = int(dotAccSatEXT(uvec2(u, 2), uvec2(u, 3), 7u));
    O[2] = int(dotAccSatEXT(uvec2(u, 60000), uvec2(u, 60000), 4000000000u));
    O[3] = dotAccSatEXT(ivec3(i, -2, 3), ivec3(4, 5, 6), -9);
    O[4] = dotAccSatEXT(ivec2(i * 10000, -2), ivec2(i * 10000, 5), 2147000000);
    O[5] = dotAccSatEXT(ivec2(-i * 10000, 2), ivec2(i * 10000, -5), -2147000000);
    O[6] = dotAccSatEXT(ivec2(i, 3), uvec2(4, 5), -100);
}
"""
    source = source.replace(
        "int i = O[0];", "int i = O[0]; if (gl_LocalInvocationIndex > 0u) return;"
    )
    result = values(tmp_path, source, target, 7, start=3)
    assert result == [3, 22, -1, 11, 2147483647, -2147483648, -73]


BYTES = """
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
layout(std430, binding = 1) buffer Bytes { int8_t s; uint8_t u; u8vec3 v; int8_t row[8]; uint8_t rest[]; } bytes;
void main() {
    int i = int(gl_LocalInvocationIndex);
    if (i == 0) { bytes.s = int8_t(-5); bytes.u = uint8_t(250); bytes.v = u8vec3(1, 2, 3); bytes.v.y = uint8_t(9); }
    bytes.row[i * 2] = int8_t(-i);
    bytes.rest[i] = uint8_t(200 + i);
    barrier();
    memoryBarrierBuffer();
    if (i == 0) {
        O[0] = int(bytes.s) + int(bytes.u);
        O[1] = int(bytes.v.x) * 100 + int(bytes.v.y) * 10 + int(bytes.v.z);
        O[2] = int(bytes.row[2]) * 10 + int(bytes.row[6]);
        O[3] = int(bytes.rest[3]) + int(bytes.rest[1]);
        O[4] = int(bytes.row[1]);
    }
}
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "slang"])
def test_bytes_in_a_block(tmp_path, target):
    """HLSL reads and writes no bytes; four invocations write to one word here."""
    buffers = [("i", [0] * 5), ("i", [0] * 24)]
    out, stored = kernel_values(tmp_path, HEAD + BYTES, target, buffers, 1, ".comp")
    assert out == [245, 193, -13, 404, 0]
    if target == "directx":
        raw = b"".join((word & 0xFFFFFFFF).to_bytes(4, "little") for word in stored)
        expected = [251, 250, 0, 0, 1, 9, 3, 0, 0, 255, 0, 254, 0, 253, 0]
        assert list(raw[:19]) == [*expected, 200, 201, 202, 203]


@pytest.mark.parametrize("stage", ["vert", "frag"])
def test_doubles_between_stages_in_hlsl(tmp_path, stage):
    """DXC: "cannot be used as shader inputs or outputs"."""
    source = {
        "vert": (
            "layout(location = 0) in dvec2 a;\nvoid main() { gl_Position = vec4(vec2(a), 0, 1); }"
        ),
        "frag": (
            "layout(location = 0) flat in dvec2 a;\nlayout(location = 0) out vec4 o;\n"
            "void main() { o = vec4(vec2(a), 0, 1); }"
        ),
    }[stage]
    with pytest.raises(ValueError, match="no 64-bit values"):
        translated(tmp_path, "#version 460\n" + source, "directx", stage)


def test_hip_faces_of_layered_cubes_are_numbered(tmp_path):
    path = tmp_path / "faces.hip"
    path.write_text(
        "#include <hip/hip_runtime.h>\n"
        "__global__ void faces(hipSurfaceObject_t cubes, float4* out) {\n"
        "  int x = threadIdx.x; int face = 2; int layer = 3; float4 b;\n"
        "  surfCubemapLayeredread<float4>(&b, cubes, x * sizeof(float4), 1, face, layer);\n"
        "  surfCubemapLayeredwrite(b, cubes, x * sizeof(float4), 0, face, layer);\n"
        "  out[x] = b;\n}\n"
    )
    for target, vector in {
        "directx": "int3",
        "metal": "int3",
        "opengl": "ivec3",
        "slang": "int3",
        "wgsl": "vec3<i32>",
    }.items():
        code = " ".join(crosstl.translate(str(path), target).split())
        code = code.replace("((layer * 6) + face)", "layer * 6 + face")
        assert f"{vector}(x, 1, layer * 6 + face)" in code, code
        assert f"{vector}(x, 0, layer * 6 + face)" in code, code
    hip = " ".join(crosstl.translate(str(path), "hip").split())
    assert "cgl_cube_array_load<float4>(cubes, make_int4(x, 1, face, layer))" in hip


@pytest.mark.parametrize(
    "target", ["directx", "opengl", "vulkan", "slang", "wgsl", "metal"]
)
def test_four_arguments_are_not_four_cube_coordinates(tmp_path, target):
    source = """
layout(rgba32f, binding = 1) uniform readonly imageCubeArray many;
ivec3 pick_texel(int x, int y, int f, int offset_x) {
    return ivec3(x + offset_x, y, f);
}
void main() {
    int x = int(gl_GlobalInvocationID.x);
    O[x + 1] = int(imageLoad(many, pick_texel(x, 1, 2, 1)).x);
}
"""
    code = translated(
        tmp_path, HEAD.replace("local_size_x = 4", "local_size_x = 3") + source, target
    )
    # The helper changes x. Treating its four arguments as x, y, face, layer
    # used to read (x, 1, 8) instead of (x + 1, 1, 2).
    if target == "vulkan":
        assert "OpFunctionCall" in code
    else:
        assert "pick_texel(x, 1, 2, 1)" in code


def test_cube_array_coordinate_variable_keeps_its_face_and_layer(tmp_path):
    path = tmp_path / "cubes.cgl"
    path.write_text(
        """@compute
@stage_entry
fn faces(@format(rgba32f) imageCubeArray cubes, @format(rgba32f) imageCubeArray other) {
    var coord: vec4<i32> = vec4<i32>(0, 1, 2, 3);
    var value: vec4<f32> = imageLoad(cubes, coord);
    imageStore(other, vec3<i32>(0, 1, 2), value);
}
""",
        encoding="utf-8",
    )
    hip = crosstl.translate(str(path), "hip", format_output=False)
    assert "cgl_cube_array_load<float4>(cubes, coord)" in hip
    assert "surf2DLayeredwrite" in hip
    if validators.available("hip"):
        verdict = validators.validate("hip", hip, "compute")
        assert verdict.accepted, verdict.log
    glsl = crosstl.translate(str(path), "opengl", format_output=False)
    assert (
        "imageLoad(cubes, ivec3(coord.x, coord.y, ((coord.w * 6) + coord.z)))" in glsl
    )
    assert "imageStore(other, ivec3(0, 1, 2), value)" in glsl
    if validators.available("glsl"):
        verdict = validators.validate("glsl", glsl, "compute")
        assert verdict.accepted, verdict.log
