"""GLSL output of unsized resource arrays that an index without a bound reaches."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.fixed_sampler_contracts import (
    parse_fixed_sampler_contract,
)
from crosstl.translator.codegen.glsl_vulkan_extensions import vulkan_only_extension
from crosstl.translator.codegen.resource_array_bounds import (
    ResourceArrayIndexUnboundedError,
)

GLSLANG = shutil.which("glslang") or shutil.which("glslangValidator")


def _shader(resources, value, statements=""):
    return f"""shader main {{
    struct V {{ vec2 uv; }};
    {resources}
    fragment {{
        vec4 main(@flat int i @location(0)) @location(0) {{
            {statements}
            return {value};
        }}
    }}
}}
"""


def _translate(tmp_path, source, suffix="cgl", target="opengl"):
    path = tmp_path / f"arrays.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target)


def _check(tmp_path, code, opengl=True, *, stage="frag"):
    """Compile ``code`` for Vulkan, and for OpenGL unless it is a Vulkan program."""
    if not GLSLANG:
        return
    path = tmp_path / f"out.{stage}"
    path.write_text(code, encoding="utf-8")
    output = str(tmp_path / "out.spv")
    commands = [["-V", "--target-env", "vulkan1.2", "-o", output]]
    if opengl:
        commands.append(["-l"])
    for options in commands:
        result = subprocess.run(
            [GLSLANG, *options, str(path)], capture_output=True, text=True, check=False
        )
        assert result.returncode == 0, result.stdout + result.stderr


SAMPLE = "texture(tex[nonuniformEXT(i)], vec2(0.5))"


@pytest.mark.parametrize(
    ("resources", "value", "size"),
    [
        ("sampler2D tex[] @binding(0);", SAMPLE, "gl_MaxTextureImageUnits"),
        (
            "sampler2D base @binding(0); sampler2D tex[] @binding(1);",
            f"{SAMPLE} + texture(base, vec2(0.5))",
            "gl_MaxTextureImageUnits - 1",
        ),
        (
            "sampler2D tex[] @binding(3);",
            SAMPLE,
            "min(gl_MaxTextureImageUnits, gl_MaxCombinedTextureImageUnits - 3)",
        ),
        (
            "texture2D tex[] @binding(0); sampler s @binding(1);",
            "texture(tex[nonuniformEXT(i)], s, vec2(0.5))",
            "gl_MaxTextureImageUnits",
        ),
        (
            "image2D tex[] @rgba8 @binding(1);",
            "imageLoad(tex[i], ivec2(0))",
            "min(gl_MaxFragmentImageUniforms, gl_MaxImageUnits - 1)",
        ),
    ],
    ids=["alone", "after-another", "gap", "separate-sampler", "image"],
)
def test_the_array_takes_the_units_that_are_left(tmp_path, resources, value, size):
    code = _translate(tmp_path, _shader(resources, value))

    assert f"tex[{size}];" in " ".join(code.split())
    assert "tex[];" in code
    _check(tmp_path, code)


def test_the_limit_is_that_of_the_stage(tmp_path):
    source = """shader main {
    sampler2D tex[] @binding(0);
    RWStructuredBuffer<vec4> result @binding(0);
    compute {
        layout(local_size_x = 1) in;
        void main(uvec3 id @gl_GlobalInvocationID) {
            result[id.x] = textureLod(tex[id.y], vec2(0.5), 0.0);
        }
    }
}
"""
    assert "tex[gl_MaxComputeTextureImageUnits];" in _translate(tmp_path, source)


def test_a_bounded_index_still_sizes_the_array(tmp_path):
    code = _translate(
        tmp_path,
        _shader("sampler2D tex[] @binding(0);", "texture(tex[i & 3], vec2(0.5))"),
    )

    assert "tex[4];" in code


@pytest.mark.parametrize(
    ("resources", "value", "advice"),
    [
        (
            "sampler2D tex[] @binding(0); sampler2D base @binding(1);",
            f"{SAMPLE} + texture(base, vec2(0.5))",
            "higher binding than base",
        ),
        (
            "sampler2D tex[] @binding(0); sampler2D more[] @binding(1);",
            f"{SAMPLE} + texture(more[i], vec2(0.5))",
            "declare the array with a size (",
        ),
        (
            "StructuredBuffer<vec4> tex[] @binding(0); StructuredBuffer<vec4> base @binding(1);",
            "tex[i][0] + base[0]",
            "higher binding than base",
        ),
    ],
    ids=["texture-above", "two-arrays", "buffers"],
)
def test_an_array_that_opengl_cannot_size_is_refused(
    tmp_path, resources, value, advice
):
    with pytest.raises(ResourceArrayIndexUnboundedError) as error:
        _translate(tmp_path, _shader(resources, value))

    assert advice in str(error.value)


def test_an_array_that_a_function_takes_is_refused(tmp_path):
    source = _shader("sampler2D tex[] @binding(0);", "pick(tex, i)").replace(
        "    fragment {",
        "    vec4 pick(sampler2D t[], int k) { return texture(t[k], vec2(0.5)); }\n"
        "    fragment {",
    )
    with pytest.raises(ResourceArrayIndexUnboundedError):
        _translate(tmp_path, source)


def test_the_arrays_of_a_ray_query_program_stay_unsized(tmp_path):
    code = _translate(
        tmp_path,
        _shader(
            """accelerationStructureEXT scene @binding(0);
    StructuredBuffer<V> vertices[] @set(1) @binding(0);
    sampler2D first[] @set(2) @binding(0);
    sampler2D second[] @set(3) @binding(0);""",
            "texture(first[i], vertices[i][0].uv) + texture(second[i], vertices[i][0].uv)",
            """rayQueryEXT q;
            rayQueryInitializeEXT(q, scene, 0u, 255u, vec3(0.0), 0.0, vec3(1.0), 9.0);
            rayQueryProceedEXT(q);""",
        ),
    )

    assert "vertices[];" in code
    assert code.count("first[];") == code.count("second[];") == 1
    assert "#extension GL_EXT_nonuniform_qualifier : require" in code
    _check(tmp_path, code, opengl=False)


def test_two_filters_on_a_metal_texture_heap(tmp_path):
    # Each filter uses a separate descriptor array. Neither needs consecutive OpenGL units.
    source = """#include <metal_stdlib>
using namespace metal;
struct Part { array<texture2d<float>, 2> maps; };
struct Mesh { constant Part* parts; };
constexpr sampler smoothFilter(coord::normalized, address::clamp_to_edge, filter::linear);
constexpr sampler pointFilter(coord::normalized, address::clamp_to_edge, filter::nearest);
float4 shade(texture2d<float> a, texture2d<float> b) {
    return a.sample(smoothFilter, float2(0.375, 0.5), level(0)) +
        4.0 * b.sample(pointFilter, float2(0.375, 0.5), level(0));
}
kernel void run(constant Mesh* meshes [[buffer(0)]], device float4* o [[buffer(2)]],
                texture2d<float> fallback [[texture(7)]], uint i [[thread_position_in_grid]]) {
    constant Part& part = meshes[i].parts[1];
    o[i] = shade(part.maps[0], part.maps[1]) + fallback.read(uint2(0));
}
"""
    code = _translate(tmp_path, source, "metal")

    assert "#extension GL_EXT_buffer_reference : require" in code
    assert code.count("#extension GL_EXT_nonuniform_qualifier : require") == 1
    # clang-format can wrap both the binding macro and the second declaration.
    declarations = " ".join(code.split())
    heap = "ResourceDescriptorHeap_texture2D"
    records = parse_fixed_sampler_contract(code)
    assert len(records) == 2
    filters = {record["name"]: record for record in records}
    for sampler, mode, name, binding, unit in (
        ("smoothFilter", "linear", heap, "CROSSGL_BINDING(0, 3, 0)", 0),
        ("pointFilter", "nearest", f"{heap}_pointFilter", "binding = 1", 1),
    ):
        declaration = f"uniform sampler2D {name}[];"
        assert declarations.count(declaration) == 1
        assert f"layout({binding}) {declaration}" in declarations
        assert f"{name}[nonuniformEXT(" in code
        record = filters[sampler]
        assert record["uniforms"] == [{"texture": heap, "uniform": name, "unit": unit}]
        assert record["state"]["min_filter"] == record["state"]["mag_filter"] == mode
    assert "layout(binding = 7) uniform sampler2D fallback;" in declarations
    assert "gl_Max" not in code
    _check(tmp_path, code, opengl=False, stage="comp")


def test_runtime_descriptors_with_pointer_arithmetic(tmp_path):
    source = """#version 460
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_nonuniform_qualifier : require
layout(buffer_reference, std430) readonly buffer Indices { uint value; };
layout(push_constant) uniform Push { Indices ptr; } pc;
layout(set = 0, binding = 0) uniform sampler2D linearMaps[];
layout(set = 0, binding = 1) uniform sampler2D pointMaps[];
layout(set = 0, binding = 2) uniform sampler2D base;
layout(location = 0) out vec4 color;
void main() {
    uint i = pc.ptr[1].value;
    color = texture(linearMaps[nonuniformEXT(i)], vec2(0.5))
          + texture(pointMaps[nonuniformEXT(i)], vec2(0.5))
          + texture(base, vec2(0.5));
}
"""
    code = _translate(tmp_path, source, "frag")

    assert "#extension GL_EXT_buffer_reference2 : require" in code
    assert "linearMaps[];" in code and "pointMaps[];" in code
    assert "uniform sampler2D base;" in code
    _check(tmp_path, code, opengl=False)


def test_runtime_descriptors_in_a_mesh_fragment_shader(tmp_path):
    source = """#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_EXT_nonuniform_qualifier : require
layout(location = 0) perprimitiveEXT flat in uint i;
layout(set = 0, binding = 0) uniform sampler2D first[];
layout(set = 0, binding = 1) uniform sampler2D second[];
layout(location = 0) out vec4 color;
void main() {
    color = texture(first[nonuniformEXT(i)], vec2(0.5))
          + texture(second[nonuniformEXT(i)], vec2(0.5));
}
"""
    code = _translate(tmp_path, source, "frag")

    assert "perprimitiveEXT" in code
    assert "first[];" in code and "second[];" in code
    _check(tmp_path, code, opengl=False)


def test_commented_and_disabled_extensions_do_not_change_the_resource_rules():
    inactive = """// #extension GL_EXT_buffer_reference : enable
/*
#extension GL_EXT_mesh_shader : require
*/
#extension GL_EXT_ray_tracing : disable
"""
    assert vulkan_only_extension(inactive) is None
    command = "#extension /* profile */ GL_EXT_buffer_reference2 : require"
    match = vulkan_only_extension(inactive + command + "\n")
    assert match and match.end() == len(inactive + command)


@pytest.mark.parametrize("target", ["opengl", "metal", "hlsl"])
def test_glsl_marks_a_constructed_sampler_as_non_uniform(tmp_path, target):
    source = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) uniform texture2D tex[];
layout(set = 1, binding = 0) uniform sampler s;
layout(location = 0) in vec2 uv;
layout(location = 1) flat in int i;
layout(location = 0) out vec4 color;
void main() { color = texture(nonuniformEXT(sampler2D(tex[i], s)), uv); }
"""
    code = _translate(tmp_path, source, "frag", target)

    if target == "opengl":
        assert "cgl_nonuniform_tex(int(i), uv)" in code
        assert "texture(tex[nonuniformEXT(element)], a2)" in code
        _check(tmp_path, code)
    elif target == "hlsl":
        assert "tex[NonUniformResourceIndex(input.i)].Sample(s, input.uv)" in code
    else:
        assert "tex[input.i].texture.sample(s, input.uv)" in code


def test_glsl_marks_a_constructed_shadow_sampler_as_non_uniform(tmp_path):
    source = """#version 450
#extension GL_EXT_nonuniform_qualifier : require
layout(set = 0, binding = 0) uniform texture2D tex[4];
layout(set = 1, binding = 0) uniform samplerShadow s;
layout(location = 0) flat in int i;
layout(location = 0) out vec4 color;
void main() { color = vec4(texture(nonuniformEXT(sampler2DShadow(tex[i], s)), vec3(0.5))); }
"""
    code = _translate(tmp_path, source, "frag", "cgl")

    assert "textureCompare(tex[nonuniformEXT(input.i)], s," in code
