"""Metal output of the SIMD-group lane numbers that task and mesh shaders read."""

import pytest

import crosstl
from tests.metal_compiler import compile_where_available

HLSL = """
struct Payload {{ uint count; }};
{payload}
uint lanes() {{ return WaveGetLaneIndex() + WaveGetLaneCount(); }}
{entry}
"""
MESH = """
struct Corner { float4 position : SV_Position; };
[outputtopology("triangle")] [numthreads(4, 1, 1)]
void MSMain(uint g : SV_GroupIndex, in payload Payload p, out indices uint3 t[2], out vertices Corner v[4]) {
    SetMeshOutputCounts(4, 2);
    v[g].position = float4(lanes(), WaveActiveSum(1), p.count, 1);
    if (g < 2) t[g] = uint3(0, 1, 2);
}
"""
TASK = """
[numthreads(4, 1, 1)] void ASMain(uint g : SV_GroupIndex) {
    shared_payload.count = lanes() + WaveActiveCountBits(g > 1);
    DispatchMesh(1, 1, 1, shared_payload);
}
"""
GLSL_TASK = """
#version 460
#extension GL_EXT_mesh_shader : require
#extension GL_KHR_shader_subgroup_ballot : require
layout(local_size_x = 8) in;
struct Payload { uint kept[8]; };
taskPayloadSharedEXT Payload payload;
void main() {
    uvec4 votes = subgroupBallot(gl_LocalInvocationIndex % 2 == 0);
    payload.kept[subgroupBallotExclusiveBitCount(votes)] = gl_SubgroupInvocationID + gl_SubgroupSize;
    EmitMeshTasksEXT(subgroupBallotBitCount(votes), 1, 1);
}
"""


def _metal(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    text = crosstl.translate(str(path), "metal", format_output=False)
    compile_where_available(tmp_path, text)
    return " ".join(text.split())


@pytest.mark.parametrize(
    "stage, entry, payload",
    [("mesh", MESH, ""), ("object", TASK, "groupshared Payload shared_payload;")],
)
def test_a_helper_reads_the_lane_numbers(tmp_path, stage, entry, payload):
    metal = _metal(
        tmp_path, "stage.hlsl", HLSL.format(payload=payload, entry=entry).lstrip()
    )

    head = metal[metal.index(f"[[{stage}") :].split("{", 1)[0]
    assert "uint crossglWaveLaneIndex [[thread_index_in_simdgroup]]" in head
    assert "uint crossglWaveLaneCount [[threads_per_simdgroup]]" in head
    assert "lanes(crossglWaveLaneIndex, crossglWaveLaneCount)" in metal


def test_a_task_shader_counts_the_votes_below_its_lane(tmp_path):
    metal = _metal(tmp_path, "cull.task", GLSL_TASK.lstrip())

    head = metal[metal.index("[[object") :].split("{", 1)[0]
    assert "[[thread_index_in_simdgroup]]" in head
    assert "[[threads_per_simdgroup]]" in head
