"""Arrays of buffers, textures, images and samplers in WGSL, which binds each element on its own."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from tests.test_translator.test_memory_views import _results

BUFFERS = """
struct Item { float3 position; uint count; };
RWStructuredBuffer<uint> tables[3] : register(u0);
RWStructuredBuffer<Item> items[2] : register(u3);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    uint k = tables[0][0];
    tables[k][1] = tables[k + 1][0] + 5;
    tables[k + 1][1] += 7;
    uint old;
    InterlockedAdd(tables[k][2], 3, old);
    for (uint j = 0; j < 2; j++) { items[j][1].count = j + 40; }
    tables[0][3] = items[k][1].count;
}
"""
TEXTURES = """
Texture2D maps[3] : register(t0);
SamplerState states[2] : register(s0);
SamplerComparisonState compare : register(s2);
Texture2DArray<float> shadows[2] : register(t5);
cbuffer Chosen : register(b0) { int map; int state; };
float4 main(float2 uv : TEXCOORD0, nointerpolation int n : N) : SV_Target
{
    float4 colour = maps[map].Sample(states[state], uv);
    colour += maps[NonUniformResourceIndex(n)].SampleBias(states[0], uv, 1.0);
    colour += shadows[n].SampleCmp(compare, float3(uv, 1), 0.5);
    colour += maps[n].Load(int3(0, 1, 0));
    return colour;
}
"""
IMAGES = """
#include <metal_stdlib>
using namespace metal;
kernel void fill(array<texture2d<float>, 2> maps [[texture(0)]],
                 array<texture2d<float, access::write>, 2> slots [[texture(2)]],
                 constant int& k [[buffer(0)]], uint i [[thread_position_in_grid]])
{
    slots[k].write(maps[k].read(uint2(i, 0)), uint2(i, 1));
    slots[1].write(maps[0].read(uint2(0)), uint2(0));
}
"""


def _wgsl(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    naga = shutil.which("naga")
    if naga:
        written = tmp_path / "shader.wgsl"
        written.write_text(code, encoding="utf-8")
        checked = subprocess.run([naga, str(written)], capture_output=True, text=True)
        assert checked.returncode == 0, checked.stderr + code
    return code


def test_buffers_chosen_at_run_time_have_the_values_of_the_source(tmp_path):
    buffers = [[1, 0, 0, 0], [0, 0, 10, 0], [20, 1, 0, 0], [0] * 8, [0] * 8]
    first, second, third, low, high = _results(
        tmp_path, "wgsl", BUFFERS, ".hlsl", buffers
    )
    assert second == [0, 25, 13, 0]
    assert third == [20, 8, 0, 0]
    # Items take 16 bytes, so element 1 keeps its count in word 7.
    assert (low[7], high[7], first[3]) == (40, 41, 41)


def test_a_sample_of_a_chosen_texture_takes_its_gradients_before_the_branch(tmp_path):
    code = _wgsl(tmp_path, TEXTURES, ".hlsl")
    assert "textureSampleGrad(maps_2, states_0" in code
    assert "textureSampleGrad(maps_1, states_1" in code
    assert "exp2(" in code
    # A shadow comparison has no gradient form, so both are computed.
    compared = code[code.index("textureSampleCompare(shadows_0") :]
    assert compared.index("shadows_1") < compared.index("if (")
    assert not re.search(r"\b(maps|states|shadows)\[", code)


def test_an_entry_point_may_take_arrays_of_textures(tmp_path):
    code = _wgsl(tmp_path, IMAGES, ".metal")
    for name in ("maps_0", "maps_1", "slots_0", "slots_1"):
        assert re.search(rf"var {name}: texture_", code)
    bindings = re.findall(r"@binding\((\d+)\)", code)
    assert len(bindings) == len(set(bindings))


def test_constant_buffers_and_nested_arrays(tmp_path):
    code = _wgsl(
        tmp_path,
        """
        struct Light { float4 colour; };
        ConstantBuffer<Light> lights[2];
        Texture2D grid[2][2]; SamplerState state;
        RWStructuredBuffer<float4> outp;
        [numthreads(1, 1, 1)] void main(uint3 i : SV_DispatchThreadID)
        { outp[0] = lights[i.x].colour + grid[i.y][1].SampleLevel(state, 0.5, 0); }
        """,
        ".hlsl",
    )
    assert "grid_3" in code
    assert "lights[" not in code


def test_an_array_of_unknown_length_is_refused(tmp_path):
    source = TEXTURES.replace("maps[3]", "maps[]")
    with pytest.raises((TranslationDiagnostic, ValueError), match="maps"):
        _wgsl(tmp_path, source, ".hlsl")
