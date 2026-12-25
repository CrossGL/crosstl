"""Functions of ray tracing shaders that take a resource, in an HLSL library that exports its functions."""

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#version 460
#extension GL_EXT_ray_tracing : require
layout(location = 0) rayPayloadInEXT vec3 hit;
layout(binding = 1) uniform sampler2D images[3];
struct Sphere { vec3 center; float radius; uint words[3]; };
layout(binding = 2, scalar) buffer Spheres { uint count; Sphere spheres[]; };
float half_of(float x) { return x * 0.5; }
vec4 look(sampler2D image, vec2 uv) { return textureLod(image, uv, 0.0); }
void main() {
    Sphere sphere = spheres[gl_PrimitiveID];
    hit = look(images[1], vec2(half_of(sphere.radius))).xyz + sphere.center;
}
"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="directx")


def test_functions_that_take_a_resource_are_not_exported(tmp_path):
    code = re.sub(r"\s+", " ", _translate(tmp_path, "shader.rchit", SOURCE))
    signature = r"static float4 look\(Texture2D image, SamplerState \w+, float2 uv\)"
    # The declaration and the definition.
    assert len(re.findall(signature, code)) == 2
    assert "static float half_of" not in code


def test_other_stages_keep_their_functions(tmp_path):
    source = """#version 460
    layout(location = 0) out vec4 color;
    layout(binding = 1) uniform sampler2D image;
    vec4 look(sampler2D image, vec2 uv) { return textureLod(image, uv, 0.0); }
    void main() { color = look(image, vec2(0.5)); }
    """
    assert "static float4 look" not in _translate(tmp_path, "shader.frag", source)


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
def test_dxc_exports_the_library(tmp_path):
    path = tmp_path / "shader.hlsl"
    path.write_text(_translate(tmp_path, "shader.rchit", SOURCE))
    result = subprocess.run(
        ["dxc", "-T", "lib_6_6", "-default-linkage", "external", str(path)]
        + ["-Fo", str(tmp_path / "shader.dxil")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
