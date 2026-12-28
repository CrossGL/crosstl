"""HLSL lowered to SPIR-V with Direct3D's memory layout and register classes, as a translation matrix cell runs it."""

import pytest

from tests.conformance import interface, vulkan_resources
from tools.coverage import execution, lowering, validators

FLOAT3 = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float3> outp : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    outp[i] = float3(fin[i], fin[i + 1u], fin[i + 2u]);
}
"""
MODULE = """; SPIR-V
               OpCapability Shader
               OpMemoryModel Logical GLSL450
               OpEntryPoint GLCompute %1 "main"
               OpExecutionMode %1 LocalSize 1 1 1
               OpSource HLSL 600
               OpName %1 "main"
"""


def test_the_scalar_layout_is_declared_before_the_first_debug_instruction():
    declared = lowering.with_scalar_layout(MODULE)
    lines = declared.splitlines()
    at = lines.index(lowering.SCALAR_LAYOUT)
    assert lines[at - 1].strip().startswith("OpExecutionMode")
    assert lines[at + 1].strip().startswith("OpSource HLSL")
    assert lowering.with_scalar_layout(declared) == declared


def test_only_hlsl_has_a_direct3d_layout():
    assert set(lowering.DX_LAYOUT) == {"hlsl"}


@pytest.mark.skipif(not lowering.can_lower("hlsl"), reason="DXC is not installed")
def test_a_float3_element_takes_twelve_bytes_in_direct3d_layout(tmp_path):
    vulkan, log = lowering.lower("hlsl", FLOAT3, keep_bindings=True)
    assert vulkan, log
    direct3d, log = lowering.lower("hlsl", FLOAT3, keep_bindings=True, dx_layout=True)
    assert direct3d, log
    assert "ArrayStride 16" in vulkan and lowering.SCALAR_LAYOUT not in vulkan
    assert "ArrayStride 12" in direct3d and lowering.SCALAR_LAYOUT in direct3d
    if validators.command("spirv-as") and validators.command("spirv-val"):
        # The declaration makes the harness validate the module under the scalar block layout it relies on.
        path = tmp_path / "probe.spvasm"
        path.write_text(direct3d)
        from tests.conformance import validators as harness

        assert harness.spirv_layout_flags(path) == ["--scalar-block-layout"]


SAMPLED = """Texture2D<float4> tex : register(t3);
SamplerState smp : register(s0);
RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    outp[i] = tex.SampleLevel(smp, float2(fin[i], 0.5), 0.0).x;
}
"""


@pytest.mark.skipif(not lowering.can_lower("hlsl"), reason="DXC is not installed")
@pytest.mark.parametrize("texture", [0, 3])
def test_images_samplers_and_buffers_get_separate_bindings(tmp_path, texture):
    # DXC gives s0, u0 and t0 the same Vulkan binding. Also check a nonzero texture register keeps its offset.
    source = SAMPLED.replace("register(t3)", f"register(t{texture})")
    path = tmp_path / "probe.spvasm"
    path.write_text(lowering.lower("hlsl", source, keep_bindings=True)[0])
    with pytest.raises(interface.InterfaceChanged, match="shares a binding"):
        interface.interface(path, "spirv", 1)
    path.write_text(execution.as_spirv("hlsl", source))
    found = interface.interface(path, "spirv", 1)
    assert found["bindings"] == (0, 1)
    assert [(r["type"], r["binding"]) for r in found["resources"]] == [
        (vulkan_resources.SAMPLER, 1000),
        (vulkan_resources.SAMPLED, 2000 + texture),
    ]
