"""Wave operations WGSL has no function for: the values its shaders compute with the ones it has.

WGSL output refused the min, max and bitwise scans, clustered reductions, partitions, ballot arithmetic, quad votes and
``WaveActiveAllEqual`` ("WGSL has no subgroup built-in function for WavePrefixInclusiveMin"). SPIR-V has an
instruction for each, so its results on the same machine are the expected ones.
"""

import pytest

import crosstl
from crosstl.translator.semantics import PartitionedWaveUnsupportedError
from tests.test_translator.test_memory_views import _results
from tests.test_translator.test_wgsl_subgroup_operations import _naga
from tools.coverage import validators

LANES = 32
SHADER = """
shader Waves {{
    {declarations}
    compute {{
        layout(local_size_x = 32, local_size_y = 1, local_size_z = 1) in;
        buffer uint* inp;
        buffer uint* outp;
        void main() {{
            uint i = gl_LocalInvocationIndex;
            uint u = inp[i];
            int n = int(u) - 20;
            float f = float(n) * 0.5;
            bool b = (u & 1u) != 0u;
            {body}
        }}
    }}
}}
"""
VALUES = [(i * 37 + 11) % 41 for i in range(LANES)]
EVERY_LANE = "outp[i] = {value};"
SOME_LANES = "if (u % 3u != 0u) {{ outp[i] = {value}; }}"
# Operation -> a uint that depends on every bit of its result.
OPERATIONS = {
    "inclusive min": "uint(WavePrefixInclusiveMin(n))",
    "exclusive min": "uint(WavePrefixExclusiveMin(n))",
    "inclusive max": "floatBitsToUint(WavePrefixInclusiveMax(f))",
    "exclusive max": "floatBitsToUint(WavePrefixExclusiveMax(f))",
    "inclusive and": "WavePrefixInclusiveBitAnd(u)",
    "exclusive and": "WavePrefixExclusiveBitAnd(u)",
    "inclusive or": "WavePrefixInclusiveBitOr(u)",
    "exclusive or": "WavePrefixExclusiveBitOr(u)",
    "inclusive xor": "WavePrefixInclusiveBitXor(uvec2(u, u * 3u)).y",
    "exclusive xor": "WavePrefixExclusiveBitXor(uvec2(u, u * 3u)).y",
    "clustered sum": "uint(WaveClusteredSum(n, 4u))",
    "clustered product": "WaveClusteredProduct(u, 2u)",
    "clustered min": "uint(WaveClusteredMin(ivec2(n, -n), 4u).y)",
    "clustered max": "floatBitsToUint(WaveClusteredMax(f, 2u))",
    "clustered and": "WaveClusteredBitAnd(u, 4u)",
    "clustered or": "WaveClusteredBitOr(u, 2u)",
    "clustered xor": "WaveClusteredBitXor(u, 4u)",
    "nested": "WaveClusteredSum(WavePrefixInclusiveMax(u), 4u)",
    "all equal": (
        "(WaveActiveAllEqual(u) ? 1u : 0u) + (WaveActiveAllEqual(u / 64u) ? 2u : 0u)"
    ),
    "all equal vector": "WaveActiveAllEqual(vec2(1.0, f)) ? 1u : 0u",
    "all equal bool": "WaveActiveAllEqual(b) ? 1u : 0u",
    "count": "WaveBallotBitCount(WaveActiveBallot(b) | uvec4(0u, 7u, 7u, 7u))",
    "inclusive count": "WaveBallotInclusiveBitCount(WaveActiveBallot(b))",
    "exclusive count": "WaveBallotExclusiveBitCount(WaveActiveBallot(b))",
    "lowest": "WaveBallotFindLSB(WaveActiveBallot(true))",
    "highest": "WaveBallotFindMSB(WaveActiveBallot(true))",
    "bit": "WaveBallotBitExtract(WaveActiveBallot(b), i & 3u) ? 1u : 0u",
    **{
        f"{name} mask": f"gl_Subgroup{name}Mask.x + gl_Subgroup{name}Mask.y"
        for name in ("Eq", "Ge", "Gt", "Le", "Lt")
    },
    "own bit": "WaveInverseBallot(WaveActiveBallot(b)) ? 1u : 0u",
}


def _source(body, declarations=""):
    return SHADER.format(body=body, declarations=declarations)


def _run(tmp_path, target, source):
    buffers = [VALUES, [0xABCD] * LANES]
    return _results(tmp_path, target, source, ".cgl", buffers)[1]


@pytest.mark.parametrize("lanes", [EVERY_LANE, SOME_LANES], ids=["every", "some"])
@pytest.mark.parametrize("name", OPERATIONS)
def test_wgsl_computes_what_the_spirv_instruction_does(tmp_path, name, lanes):
    source = _source(lanes.format(value=OPERATIONS[name]))
    assert _run(tmp_path, "wgsl", source) == _run(tmp_path, "vulkan", source)


# (operation, the value lane ``i`` of 32 should get from its lane number and the values of its subgroup ``w``)
def _match(w, lane):
    return sum(1 << k for k, value in enumerate(w) if value % 4 == w[lane] % 4)


def _same(w, lane, stop):
    return [value for value in w[:stop] if value % 4 == w[lane] % 4]


COMPUTED = {
    "match": ("WaveMatch(u & 3u).x", _match),
    "partitioned": (
        "WaveMultiSum(u, WaveMatch(u & 3u))",
        lambda w, lane: sum(_same(w, lane, len(w))),
    ),
    "exclusive scan": (
        "WaveMultiPrefixSum(u, WaveMatch(u & 3u))",
        lambda w, lane: sum(_same(w, lane, lane)),
    ),
    "exclusive count": (
        "WaveMultiPrefixCountBits(b, WaveMatch(u & 3u))",
        lambda w, lane: sum(value & 1 for value in _same(w, lane, lane)),
    ),
    "rotation": ("WaveRotate(u, 1u)", lambda w, lane: w[(lane + 1) % len(w)]),
    "quad sum": (
        "QuadActiveSum(u)",
        lambda w, lane: sum(w[lane & ~3 : (lane & ~3) + 4]),
    ),
}


@pytest.mark.parametrize("name", COMPUTED)
def test_partitions_rotations_and_quad_sums(tmp_path, name):
    expression, expected = COMPUTED[name]
    source = _source(f"outp[i] = {expression};")
    size = _run(tmp_path, "vulkan", _source("outp[i] = WaveGetLaneCount();"))[0]
    waves = [VALUES[k : k + size] for k in range(0, LANES, size)]
    values = [expected(wave, lane) for wave in waves for lane in range(size)]
    assert _run(tmp_path, "wgsl", source) == values


def test_the_operations_in_functions_get_the_lane_number(tmp_path):
    declarations = """
    uint crossgl_cluster_lanes(uint x) { return x; }
    uint total(uint value) { return WaveClusteredSum(value, 4u) + crossgl_cluster_lanes(1u); }
    """
    source = _source("outp[i] = total(u);", declarations)
    assert _run(tmp_path, "wgsl", source) == _run(tmp_path, "vulkan", source)


def test_quad_votes_read_every_lane_of_the_quad(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text("""
shader Votes {
    fragment {
        in vec2 uv;
        out vec4 color;
        void main() {
            bool inside = uv.x > 0.5;
            color = vec4(QuadAll(inside) ? 1.0 : 0.0, QuadAny(inside) ? 1.0 : 0.0, WaveClusteredMax(uv.x, 4u), 1.0);
        }
    }
}
""")
    code = crosstl.translate(str(path), backend="wgsl")
    assert "crossgl_QuadAll(inside)" in code and "crossgl_QuadAny(inside)" in code
    assert code.count("quadSwapDiagonal(") == 2
    _naga(code, tmp_path)


def test_an_operand_without_a_scan_is_refused(tmp_path):
    path = tmp_path / "shader.cgl"
    path.write_text(_source("outp[i] = uint(WavePrefixInclusiveBitOr(f));"))
    with pytest.raises(PartitionedWaveUnsupportedError, match="BitOr"):
        crosstl.translate(str(path), backend="wgsl")


HLSL = """RWStructuredBuffer<uint> inp;
RWStructuredBuffer<uint> outp;
[numthreads(32, 1, 1)]
void main(uint i : SV_GroupIndex) { outp[i] = GetGroupWaveIndex() * 100u + GetGroupWaveCount(); }
"""


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang"])
def test_waves_of_a_group_are_numbered(tmp_path, target):
    """Shader Model 6.10's GetGroupWaveIndex() and GetGroupWaveCount() were refused outside HLSL."""
    buffers = [VALUES, [0] * LANES]
    values = _results(tmp_path, target, HLSL, ".hlsl", buffers)[1]
    size = _run(tmp_path, "vulkan", _source("outp[i] = WaveGetLaneCount();"))[0]
    assert values == [lane // size * 100 + LANES // size for lane in range(LANES)]


@pytest.mark.parametrize("target", ["metal", "opengl", "opencl", "cuda", "directx"])
def test_only_hlsl_keeps_the_calls(tmp_path, target):
    path = tmp_path / "shader.hlsl"
    path.write_text(HLSL)
    code = crosstl.translate(str(path), backend=target)
    assert ("GetGroupWaveIndex()" in code) == (target == "directx")


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_shuffles_of_vectors_go_by_component(tmp_path, target):
    path = tmp_path / "waves.hlsl"
    path.write_text("""RWStructuredBuffer<float4> a : register(u0);
RWStructuredBuffer<uint3> b : register(u1);
float4 next(uint i) { return a[i]; }
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    a[i] = WaveReadLaneAt(next(i), WaveGetLaneIndex() ^ 5) + WaveActiveSum(a[i]) + WavePrefixSum(a[i]);
    b[i] = WaveActiveBitXor(b[i]) + WaveMultiPrefixSum(b[i], WaveMatch(b[i].x)) + QuadReadAcrossX(b[i]);
}
""")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    entry = code[code.index("__global__") :]
    for name in (
        "WaveReadLaneAt_vec4(next(i), ",
        "WaveActiveSum_vec4(",
        "WavePrefixSum_vec4(",
        "WaveActiveBitXor_uvec3(",
        "WaveMultiPrefixSum_uvec3(",
        "QuadReadAcrossX_uvec3(",
    ):
        assert f"crossgl_{name}" in entry, code
    if target == "cuda" and validators.available("cuda"):
        verdict = validators.validate("cuda", code)
        assert verdict.accepted, verdict.log


SUBGROUPS = """#version 460
#extension GL_KHR_shader_subgroup_basic : enable
#extension GL_KHR_shader_subgroup_ballot : enable
#extension GL_KHR_shader_subgroup_vote : enable
#extension GL_KHR_shader_subgroup_arithmetic : enable
#extension GL_KHR_shader_subgroup_clustered : enable
#extension GL_KHR_shader_subgroup_shuffle : enable
#extension GL_KHR_shader_subgroup_shuffle_relative : enable
#extension GL_NV_shader_subgroup_partitioned : enable
#extension GL_EXT_shader_explicit_arithmetic_types : enable
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint a[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    uvec4 m = subgroupBallot(a[i] > 1u);
    a[i] = EXPRESSION;
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "expression",
    [
        "subgroupInclusiveAdd(uvec3(a[i])).y",
        "subgroupExclusiveAnd(a[i])",
        "uint(subgroupInclusiveMax(double(a[i])))",
        "uint(subgroupExclusiveMin(ivec2(a[i])).x)",
        "uint(subgroupMin(float16_t(a[i])))",
        "uint(subgroupInclusiveAdd(i16vec2(a[i])).y)",
        "uint(subgroupShuffle(uint8_t(a[i]), 3u))",
        "uint(subgroupAnd(a[i] > 1u))",
        "uint(subgroupOr(bvec2(a[i] > 1u)).y)",
        "subgroupBallotBitCount(m) + subgroupBallotExclusiveBitCount(m)",
        "subgroupBallotFindLSB(m) + subgroupBallotFindMSB(m)",
        "uint(subgroupInverseBallot(m)) + uint(subgroupBallotBitExtract(m, 3u))",
        "gl_SubgroupEqMask.x | gl_SubgroupGtMask.y | gl_SubgroupLeMask.x",
        "subgroupClusteredAdd(a[i], 4) + subgroupClusteredXor(uvec2(a[i]), 8).x",
        "subgroupPartitionedInclusiveAddNV(uvec2(a[i]), m).x",
        "subgroupPartitionNV(uvec2(a[i])).x",
        "uint(subgroupAllEqual(uvec2(a[i], 1)))",
        "uint(subgroupAllEqual(f16vec2(a[i]))) + uint(subgroupAllEqual(bvec2(a[i] > 1u)))",
        "subgroupShuffleXor(a[i], 1u) + subgroupShuffleUp(uvec2(a[i]), 1u).y",
    ],
)
def test_warps_have_the_subgroup_operations(tmp_path, target, expression):
    """CUDA and HIP output refused all but the operations that Shader Model 6.0 has."""
    path = tmp_path / "waves.comp"
    path.write_text(SUBGROUPS.replace("EXPRESSION", expression))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "subgroup" not in code
    if validators.available(target):
        verdict = validators.validate(target, code)
        assert verdict.accepted, verdict.log
