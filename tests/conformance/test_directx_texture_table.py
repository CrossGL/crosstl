"""The HLSL declaration stays unsized while its two views share a descriptor range."""

import struct

import pytest

from . import directx_resources, native
from .interface import InterfaceChanged, interface
from .process import run

SHADER = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
Texture2D<float4> tex[] : register(t4);
SamplerState smp : register(s0);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint k = uint(fin[0]) & 1u;
    outp[id.x] = tex[k].SampleLevel(smp, float2(fin[id.x], 0.5), 0.0).x;
}
"""


@pytest.mark.parametrize("slot", [2, 4])
def test_table_binds_distinct_consecutive_textures(
    tmp_path, d3d12_request_parser, slot
):
    source = tmp_path / "table.hlsl"
    source.write_text(SHADER.replace("t4)", f"t{slot})"))
    with pytest.raises(InterfaceChanged, match="unsized array"):
        interface(source, "hlsl", 1)
    job = interface(source, "hlsl", 1, d3d12_texture_slot=slot)
    data, views = directx_resources.views(job["extras"], 2)
    assert len(data) == 2 and data[0] != data[1]
    assert [struct.unpack_from("<2I", v) for v in views] == [
        (11, 0),
        (9, slot),
        (9 | 16, slot + 1),
    ]
    job.update(directory=str(tmp_path), threads=64)
    (tmp_path / "input.bin").write_bytes(bytes(256))
    (tmp_path / "output.bin").write_bytes(bytes(256))
    request = tmp_path / "table.bin"
    encoded, _, sizes = native.d3d12_request(job, b"DXBC" + bytes(60))
    assert sizes == [256, 256, 320, 320]
    request.write_bytes(encoded)
    checked = run([d3d12_request_parser, request, "--validate"])
    assert checked.status == "accepted", checked.log


@pytest.mark.parametrize(
    "before,after",
    [
        ("tex[]", "tex[2]"),
        ("t4)", "t2)"),
        ("s0)", "s1)"),
        ("SamplerState", "SamplerComparisonState"),
        ("Texture2D<float4>", "Texture2D<float>"),
        ("Texture2D<float4>", "Texture2DArray<float4>"),
        ("<float> fin", "<uint> fin"),
    ],
)
def test_only_the_probe_interface_can_receive_a_table(tmp_path, before, after):
    source = tmp_path / "table.hlsl"
    source.write_text(SHADER.replace(before, after))
    with pytest.raises(InterfaceChanged, match="unsized Texture2D"):
        interface(source, "hlsl", 1, d3d12_texture_slot=4)
