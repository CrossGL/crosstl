"""``texelFetch`` of a depth texture, and other queries of textures bound apart from their sampler."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
shader main {
    RWStructuredBuffer<float> o @set(0) @binding(0);
    texture2DShadow depth @set(0) @binding(1);
    texture2DArrayShadow layers @set(0) @binding(2);
    texture2DArray color @set(0) @binding(3);
    sampler filtering @set(0) @binding(4);
    float[2][3] grid(float a) {
        float m[2][3] = float[2][3](float[3](a, 2.0, 3.0), float[3](4.0, 5.0, 6.0));
        return m;
    }
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        void main(uvec3 id @gl_GlobalInvocationID) {
            vec4 texel = texelFetch(depth, ivec2(id.xy), 0);
            float m[2][3] = grid(texel.x);
            o[0] = m[id.x][id.y] + texelFetch(layers, ivec3(id), 0).x;
            o[1] = textureLod(color, filtering, vec3(0.5), 0.0).x + float(textureQueryLevels(color));
        }
    }
}
"""


def _translate(backend, tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text(SOURCE)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_slang_loads_the_value_of_a_depth_texture(tmp_path):
    slang = _translate("slang", tmp_path)
    # Nothing compares these textures, so they are declared with the four components that a load returns.
    assert "Sampler2D<float4> depth" in slang
    assert "float4 texel = depth.Load(int3(int2(id.xy), 0));" in slang
    assert "layers.Load(int4(int3(id), 0))" in slang
    # A texture sampled through its own sampler is a Texture2DArray, and its query takes one.
    assert "(Texture2DArray<float4> tex)" in slang
    # The type before a function's name lists the inner dimension first.
    assert "float[3][2] grid(float a)" in slang


def test_wgsl_loads_the_value_of_a_depth_texture(tmp_path):
    wgsl = _translate("wgsl", tmp_path)
    assert "vec4<f32>(textureLoad(depth, vec2<i32>(id.xy), 0), 0.0, 0.0, 1.0)" in wgsl


@pytest.mark.parametrize(
    ("backend", "suffix", "command"),
    [
        ("slang", "slang", ["slangc", "{}", "-target", "spirv", "-o", "{}.spv"]),
        ("wgsl", "wgsl", ["naga", "{}"]),
    ],
)
def test_compilers_accept_the_program(backend, suffix, command, tmp_path):
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    path = tmp_path / f"out.{suffix}"
    path.write_text(_translate(backend, tmp_path))
    result = subprocess.run(
        [part.format(path) for part in command], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
