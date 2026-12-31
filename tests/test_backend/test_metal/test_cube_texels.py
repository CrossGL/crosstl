"""Reads and writes of the texels of Metal cube textures by face, which other languages do on an array view."""

import pytest

import crosstl
from crosstl.backend.import_refusals import MetalImportRefused
from tools.coverage import validators

TARGETS = ("vulkan", "directx", "opengl", "slang", "wgsl")
LANGUAGES = {"vulkan": "spirv", "directx": "hlsl", "opengl": "glsl"}

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"

READS = HEADER + """
static float4 texel(texturecube<float> t, uint3 g) { return t.read(g.xy, g.z, 1); }
kernel void f(texturecube<float> s [[texture(0)]], texturecube_array<half> sa [[texture(1)]],
              depthcube<float> d [[texture(2)]], depthcube_array<float> da [[texture(3)]],
              device float4* o [[buffer(0)]], uint3 g [[thread_position_in_grid]], uint cube [[thread_index_in_threadgroup]]) {
  o[0] = s.read(g.xy, g.z) + texel(s, g);
  o[1] = float4(sa.read(g.xy, g.z, cube)) + float4(sa.read(g.xy, 1, cube + 1, 3));
  o[2].x = d.read(g.xy, 1) + d.read(g.xy, 1, 2) + da.read(g.xy, 1, 2) + da.read(g.xy, 1, 2, 3);
  o[3] = float4(sa.get_array_size(), sa.get_width(), da.get_array_size(), s.get_num_mip_levels());
}
"""

WRITES = HEADER + """
kernel void f(texturecube<float, access::write> c [[texture(0)]],
              texturecube_array<float, access::write> ca [[texture(1)]],
              device float4* o [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
  c.write(o[0], g.xy, 2);
  ca.write(o[1], g.xy, g.z, 3);
  o[2].x = ca.get_array_size();
}
"""

CHANGES = HEADER + """
kernel void f(texturecube<float, access::read_write> c [[texture(0)]],
              texturecube_array<uint, access::read_write> u [[texture(1)]],
              device float4* o [[buffer(0)]], uint3 g [[thread_position_in_grid]]) {
  c.write(c.read(g.xy, g.z) * 2, g.xy, g.z);
  o[0] = float4(u.atomic_fetch_add(g.xy, g.z, 2, uint4(1)));
}
"""


def translated(tmp_path, source, target):
    path = tmp_path / "program.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source", [READS, WRITES, CHANGES], ids=["reads", "writes", "changes"]
)
def test_texels_by_face_compile(tmp_path, source, target):
    if target == "wgsl" and source is CHANGES:
        pytest.skip("WGSL has no atomic operation on a texel")
    code = translated(tmp_path, source, target)
    language = LANGUAGES.get(target, target)
    if not validators.available(language):
        pytest.skip(f"no compiler for {target}")
    verdict = validators.validate(language, code, "compute")
    assert verdict.accepted, verdict.log


def test_a_face_is_a_layer(tmp_path):
    code = translated(tmp_path, READS, "cgl")
    assert "texture2DArray s @texture(0), texture2DArray sa @texture(1)" in code
    assert "texelFetch(t, uvec3(g.xy, g.z), 1)" in code
    assert "texelFetch(sa, uvec3(g.xy, cube * 6u + g.z), 0)" in code
    assert "texelFetch(sa, uvec3(g.xy, (cube + 1) * 6u + 1), 3)" in code
    assert code.count(" / 6u") == 2


def test_writes_name_the_layer(tmp_path):
    code = translated(tmp_path, WRITES, "cgl")
    assert "imageStore(c, uvec3(g.xy, 2), buffer_load(o, 0))" in code
    assert "imageStore(ca, uvec3(g.xy, 3 * 6u + g.z), buffer_load(o, 1))" in code
    assert "uint(imageSize(ca).z) / 6u" in code


def test_a_sampled_cube_keeps_its_type(tmp_path):
    source = HEADER + """
kernel void f(texturecube<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4* o [[buffer(0)]],
              uint3 g [[thread_position_in_grid]]) {
  o[0] = t.sample(s, float3(g), level(0)) + t.get_width();
}
"""
    assert "textureCube t" in translated(tmp_path, source, "cgl")
    with pytest.raises(MetalImportRefused, match="face-addressed"):
        translated(
            tmp_path, source.replace("t.get_width()", "t.read(g.xy, 1)"), "vulkan"
        )


def test_a_function_that_samples_the_cube_keeps_its_type(tmp_path):
    source = HEADER + """
static float4 lit(texturecube<float> q, sampler s, float3 d) { return q.sample(s, d, level(0)); }
kernel void f(texturecube<float> t [[texture(0)]], sampler s [[sampler(0)]], device float4* o [[buffer(0)]],
              uint3 g [[thread_position_in_grid]]) {
  o[0] = lit(t, s, float3(g)) + t.read(g.xy, 1);
}
"""
    with pytest.raises(MetalImportRefused, match="face-addressed"):
        translated(tmp_path, source, "vulkan")
