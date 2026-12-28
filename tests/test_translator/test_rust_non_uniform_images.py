"""Non-uniform texture array indices must survive rust-gpu's SPIR-V linker."""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.rust_refusals import RustLoweringRefused

from .test_codegen.test_rust_codegen import assert_generated_rust_smoke_compiles


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"probe.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="rust", format_output=False)


_HLSL = """
RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
Texture2D<float4> tex[2] : register(t2);
SamplerState smp : register(s4);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    uint k = i & 1u;
    outp[i] = tex[NonUniformResourceIndex(k)].SampleLevel(smp, float2(fin[i], 0.5), 0.0).x;
}
"""


@pytest.mark.parametrize("extent", ["2", ""])
def test_non_uniform_selection_marks_the_sampled_image(tmp_path, extent):
    code = _translate(tmp_path, _HLSL.replace("tex[2]", f"tex[{extent}]"), "hlsl")
    assert "OpCapability ShaderNonUniform" in code
    assert "OpCapability SampledImageArrayNonUniformIndexing" in code
    assert "NonUniformResourceIndex" not in code
    assert "tex.index(" in code if not extent else "tex[" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)
    if not shutil.which("spirv-dis"):
        return
    [module] = tmp_path.glob("*.spv")
    assembly = subprocess.run(
        ["spirv-dis", "--raw-id", str(module)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "OpCapability ShaderNonUniform" in assembly
    assert "OpCapability SampledImageArrayNonUniformIndexing" in assembly
    # The descriptor operand consumed by the image instruction must be decorated.
    sampled = set(re.findall(r"OpImageSampleExplicitLod %\d+ (%\d+)", assembly))
    marked = set(re.findall(r"OpDecorate (%\d+) NonUniform", assembly))
    assert sampled and sampled <= marked, assembly


def test_an_ordinary_index_does_not_enable_non_uniform_access(tmp_path):
    code = _translate(
        tmp_path, _HLSL.replace("NonUniformResourceIndex(k)", "0"), "hlsl"
    )
    assert "OpCapability ShaderNonUniform" not in code
    assert "OpCapability SampledImageArrayNonUniformIndexing" not in code
    assert "tex[" in code and ".sample_by_lod(" in code


def test_metal_argument_buffer_samples_its_selected_descriptor(tmp_path):
    source = """
#include <metal_stdlib>
using namespace metal;
struct Slot { texture2d<float> tex; };
kernel void probe(device float* outp [[buffer(0)]], device const Slot* slots [[buffer(2)]],
                  sampler smp [[sampler(0)]], uint3 id [[thread_position_in_grid]]) {
    uint k = id.x & 1u;
    outp[id.x] = slots[k].tex.sample(smp, float2(0.25, 0.5), level(0.0)).x;
}
"""
    code = _translate(tmp_path, source, "metal")
    assert "RuntimeArray<Image!(2D, type=f32, sampled)>" in code
    assert "slots_tex.index(" in code
    assert "OpCapability ShaderNonUniform" in code
    assert ".sample_by_lod(*smp" in code
    assert_generated_rust_smoke_compiles(code, tmp_path)


def test_a_non_uniform_fetch_without_a_decorated_operand_stays_refused(tmp_path):
    source = _HLSL.replace(
        "SampleLevel(smp, float2(fin[i], 0.5), 0.0)", "Load(int3(0, 0, 0))"
    )
    with pytest.raises(RustLoweringRefused, match="NonUniformResourceIndex"):
        _translate(tmp_path, source, "hlsl")
