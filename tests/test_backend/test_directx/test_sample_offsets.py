"""HLSL texel offsets given as one number, and offsets of multisample fetches."""

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """
Texture2D t : register(t0);
Texture2DMS<float4> m : register(t1);
Texture2DMSArray<float2> layers : register(t2);
Texture2D<float> d : register(t3);
Texture3D v : register(t4);
SamplerState s : register(t0, space1);
SamplerComparisonState c : register(s1);
struct Input { float4 position : SV_Position; float2 uv : TEXCOORD0; };
float4 main(Input i) : SV_Target {
    uint status;
    int2 p = int2(i.position.xy);
    float4 r = t.Sample(s, i.uv, 1) + t.SampleBias(s, i.uv, 1, 2);
    r += t.SampleGrad(s, i.uv, i.uv, i.uv, 1) + t.Gather(s, i.uv, 1);
    r += t.SampleLevel(s, i.uv, 0, 0);
    r += d.SampleCmp(c, i.uv, 0.5, 1) + d.SampleCmpLevelZero(c, i.uv, 0.5, 1);
    r += d.GatherCmp(c, i.uv, 0.5, 1) + v.Sample(s, i.uv.xyx, 1);
    r += m.Load(p, 1, int2(0, 0)) + m.Load(p, 2, int2(1, 0)) + m.Load(p, 0, 1);
    r += layers.Load(int3(p, 1), 0, int2(1, 2)).xyxy;
    TILED
    return r;
}
"""
TILED = """
    r += t.SampleLevel(s, i.uv, 0, 0, status);
    r += m.Load(p, 1, int2(0, 0), status);
    if (!CheckAccessFullyMapped(status)) r = 0;
"""
CHECKS = {
    "directx": ("out.hlsl", "dxc -T ps_6_0 -E PSMain {path}"),
    "opengl": ("out.frag", "glslangValidator {path}"),
    "vulkan": ("out.spvasm", "spirv-as --target-env vulkan1.1 -o {path}.spv {path}"),
}


def translate(tmp_path, backend, tiled=""):
    path = tmp_path / "shader.hlsl"
    path.write_text(SOURCE.replace("TILED", tiled), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_one_number_offsets_every_dimension(tmp_path):
    code = translate(tmp_path, "cgl")
    assert "textureOffset(t, s, i.uv, ivec2(1))" in code
    assert "textureOffset(t, s, i.uv, ivec2(2), 1)" in code
    assert "textureLodOffset(t, s, i.uv, 0, ivec2(0))" in code
    assert "textureGatherCompareOffset(d, c, i.uv, 0.5, ivec2(1))" in code
    assert "textureOffset(v, s, i.uv.xyx, ivec3(1))" in code


def test_multisample_offsets_move_the_position(tmp_path):
    code = translate(tmp_path, "cgl", TILED)
    assert "texelFetch(m, p, 1)" in code
    assert "texelFetch(m, ((p) + ivec2(1, 0)), 2)" in code
    assert "texelFetch(m, ((p) + ivec2(1)), 0)" in code
    assert "((ivec3(p, 1)) + ivec3(ivec2(1, 2), 0)), 0)" in code
    assert "textureResidency(texelFetch(m, p, 1)" in code
    assert "texelFetchOffset" not in code


def test_a_sampler_takes_a_sampler_register(tmp_path):
    # DXC takes the number of ``register(t0, space1)`` and ignores its class.
    assert "@ register(s0, space1)" in translate(tmp_path, "cgl")


@pytest.mark.parametrize("tiled", ["", TILED], ids=["plain", "tiled"])
@pytest.mark.parametrize("backend", list(CHECKS))
def test_output_compiles(tmp_path, backend, tiled):
    code = translate(tmp_path, backend, tiled)
    name, command = CHECKS[backend]
    path = tmp_path / name
    path.write_text(code, encoding="utf-8")
    command = command.format(path=path).split()
    if shutil.which(command[0]) is None:
        pytest.skip(f"{command[0]} is not installed")
    ran = subprocess.run(command, capture_output=True, text=True)
    assert ran.returncode == 0, ran.stdout + ran.stderr + code
    if backend == "vulkan" and shutil.which("spirv-val"):
        ran = subprocess.run(
            ["spirv-val", "--target-env", "vulkan1.1", f"{path}.spv"],
            capture_output=True,
            text=True,
        )
        assert ran.returncode == 0, ran.stdout + ran.stderr + code
