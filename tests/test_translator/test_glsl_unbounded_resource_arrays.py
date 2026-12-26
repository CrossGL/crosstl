"""GLSL output of unsized resource arrays that an index without a bound reaches."""

import shutil
import subprocess

import pytest

import crosstl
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


def _check(tmp_path, code, opengl=True):
    """Compile ``code`` for Vulkan, and for OpenGL unless it is a Vulkan program."""
    if not GLSLANG:
        return
    path = tmp_path / "out.frag"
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
