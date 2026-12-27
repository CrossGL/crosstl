"""CrossGL to OpenCL C: subgroup operations become the cl_khr_subgroup_* functions of OpenCL C 3.0."""

from __future__ import annotations

import pytest

from crosstl.translator.codegen.opencl_codegen import OpenCLLoweringRefused
from tests.test_translator.test_codegen.test_opencl_codegen import (
    _compiles,
    _kernel,
    _translate,
)

_DECLARATIONS = """        buffer uint* outp;
        buffer float* fin;
        buffer vec4* v4;
        buffer ivec2* iv;"""


def _flat(code):
    return " ".join(code.split())


def test_votes_ballots_and_lane_values(tmp_path):
    body = """            uint i = gl_GlobalInvocationID.x;
            uint lane = WaveGetLaneIndex();
            bool all = WaveActiveAllTrue(fin[i] > 0.0);
            bool any = WaveActiveAnyTrue(lane > 3u);
            bool eq = WaveActiveAllEqual(lane);
            uvec4 b = WaveActiveBallot(lane > 1u);
            uint c = WaveActiveCountBits(lane > 2u) + WavePrefixCountBits(WaveIsFirstLane());
            uint q = WaveBallotBitCount(b) + WaveBallotFindLSB(b) + WaveBallotExclusiveBitCount(b);
            bool e = WaveBallotBitExtract(b, 3u) && WaveInverseBallot(b);
            outp[i] = lane + WaveGetLaneCount() + c + q + (all ? 1u : 0u) + (any ? 2u : 0u) + (eq ? 4u : 0u) + (e ? 8u : 0u);"""
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS))
    flat = _flat(code)
    for spelling in (
        "get_sub_group_local_id()",
        "get_max_sub_group_size()",
        "(sub_group_non_uniform_all(",
        "(sub_group_non_uniform_any(",
        "(sub_group_non_uniform_all_equal(lane) != 0)",
        "uint4 b = sub_group_ballot((lane > 1u));",
        "sub_group_ballot_bit_count(sub_group_ballot((lane > 2u)))",
        "sub_group_ballot_exclusive_scan(sub_group_ballot((sub_group_elect() != 0)))",
        "sub_group_ballot_find_lsb(b)",
        "(sub_group_ballot_bit_extract(b, 3u) != 0)",
        "(sub_group_inverse_ballot(b) != 0)",
    ):
        assert spelling in flat, spelling
    assert "Wave" not in code
    _compiles(tmp_path, code)


def test_reductions_scans_and_lane_reads_of_scalars_and_vectors(tmp_path):
    body = """            uint i = gl_GlobalInvocationID.x;
            uint lane = WaveGetLaneIndex();
            float s = WaveActiveSum(fin[i]) + WaveActiveMin(fin[i]) + WavePrefixProduct(fin[i]);
            vec4 vs = WaveActiveSum(v4[i]) + WavePrefixSum(v4[i]) + WaveReadLaneAt(v4[i], 3u);
            uint x = WaveActiveBitAnd(lane) | WavePrefixInclusiveBitOr(lane) | WaveClusteredBitXor(lane, 4u);
            float r = WaveReadLaneFirst(fin[i]) + WaveReadLaneAt(fin[i], lane ^ 1u) + WaveShuffleXor(fin[i], 2u);
            float u = WaveShuffleUp(fin[i], 1u) + WaveShuffleDown(fin[i], 1u) + WaveRotate(fin[i], 1u);
            bool first = WaveActiveBitAnd(lane < 4u);
            v4[i] = vs + vec4(s + r + u);
            outp[i] = x + (first ? 1u : 0u);"""
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS))
    flat = _flat(code)
    for spelling in (
        "sub_group_non_uniform_reduce_add(fin[i])",
        "sub_group_non_uniform_reduce_min(fin[i])",
        "sub_group_non_uniform_scan_exclusive_mul(fin[i])",
        "sub_group_non_uniform_reduce_and(lane)",
        "sub_group_non_uniform_scan_inclusive_or(lane)",
        "sub_group_clustered_reduce_xor(lane, 4u)",
        "sub_group_broadcast_first(fin[i])",
        "sub_group_shuffle(fin[i], (lane ^ 1u))",
        "sub_group_shuffle_xor(fin[i], 2u)",
        "sub_group_shuffle_up(fin[i], 1u)",
        "sub_group_shuffle_down(fin[i], 1u)",
        "sub_group_rotate(fin[i], ((int)(1u)))",
        "(sub_group_non_uniform_reduce_logical_and((lane < 4u)) != 0)",
        # A vector operand is reduced lane by lane: the functions take scalars.
        "float4 cgl_sub_group_non_uniform_reduce_add_float4(float4 v) { return (float4)(sub_group_non_uniform_reduce_add(v.s0),",
        "float4 cgl_sub_group_shuffle_float4(float4 v, uint a0) {",
    ):
        assert spelling in flat, spelling
    _compiles(tmp_path, code)


def test_a_helper_function_may_use_subgroup_operations(tmp_path):
    program = "    uint total(uint x) { return WaveActiveSum(x) + WavePrefixSum(x); }"
    body = "            outp[gl_GlobalInvocationID.x] = total(WaveGetLaneIndex());"
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS, program=program))
    assert "sub_group_non_uniform_scan_exclusive_add(x)" in code
    _compiles(tmp_path, code)


def test_match_and_partitioned_operations_use_lane_loops(tmp_path):
    body = """            uint i = gl_GlobalInvocationID.x;
            uint lane = WaveGetLaneIndex();
            uvec4 m = WaveMatch(v4[i]);
            uvec4 m2 = WaveMatch(lane > 3u);
            vec4 ps = WaveMultiPrefixProduct(v4[i], m) + WaveMultiPrefixSum(v4[i], m);
            ivec2 pb = WaveMultiPrefixBitXor(iv[i], m2);
            bool lb = WaveMultiPrefixBitAnd(lane > 2u, m);
            uint cb = WaveMultiPrefixCountBits(lane > 1u, m) + WaveMultiSum(lane, m2);
            v4[i] = ps;
            iv[i] = pb;
            outp[i] = m.x + m2.y + cb + (lb ? 1u : 0u);"""
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS))
    flat = _flat(code)
    assert "uint4 cgl_wave_match_float4(float4 value) {" in flat
    # Every lane reads every component before it compares, so no shuffle is skipped by a short circuit.
    assert (
        "float4 other = (float4)(sub_group_shuffle(value.s0, lane), sub_group_shuffle(value.s1, lane),"
        in flat
    )
    assert "all(other == value)" in flat
    assert "uint4 cgl_wave_match_int(int value) {" in flat
    assert (
        "float4 cgl_wave_multi_prefix_product_float4(float4 value, uint4 mask) {"
        in flat
    )
    assert "int2 cgl_wave_multi_prefix_xor_int2(int2 value, uint4 mask) {" in flat
    assert "if (lane < self && sub_group_ballot_bit_extract(active, lane)" in flat
    # The shared pass lowers WaveMultiSum to a CrossGL lane loop before the generator runs.
    assert "uint crossgl_WaveMultiSum_uint(uint value, uint4 mask) {" in flat
    assert "WaveMatch(" not in code and "WaveMultiPrefix" not in code
    _compiles(tmp_path, code)


def test_clustered_rotation_and_cluster_sizes(tmp_path):
    body = """            uint i = gl_GlobalInvocationID.x;
            fin[i] = WaveClusteredRotate(fin[i], 1u, 4u) + WaveClusteredSum(fin[i], 8u);"""
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS))
    assert "sub_group_clustered_rotate(fin[i], ((int)(1u)), 4u)" in code
    assert "sub_group_clustered_reduce_add(fin[i], 8u)" in code
    _compiles(tmp_path, code)


@pytest.mark.parametrize(
    "expression,reason",
    [
        ("WaveClusteredSum(fin[i], 3u)", "not a constant power of two"),
        ("QuadReadAcrossX(fin[i])", "Quad"),
        ("WaveActiveBitAnd(fin[i])", "integer or bool operands"),
    ],
)
def test_operations_without_an_opencl_spelling_are_refused(
    tmp_path, expression, reason
):
    body = f"""            uint i = gl_GlobalInvocationID.x;
            fin[i] = float({expression});"""
    with pytest.raises(OpenCLLoweringRefused) as caught:
        _translate(tmp_path, _kernel(body, _DECLARATIONS))
    assert reason in str(caught.value)


@pytest.mark.parametrize("op", ["Eq", "Ge", "Gt", "Le", "Lt"])
def test_subgroup_masks_are_four_lane_builtin_values(tmp_path, op):
    body = f"""            uvec4 mask = gl_Subgroup{op}Mask;
            outp[0] = mask.y ^ gl_Subgroup{op}Mask.w;"""
    code = _translate(tmp_path, _kernel(body, _DECLARATIONS))
    assert f"uint4 mask = get_sub_group_{op.lower()}_mask();" in _flat(code)
    assert f"get_sub_group_{op.lower()}_mask().w" in _flat(code)
    _compiles(tmp_path, code)


def test_subgroup_barrier_fences_every_storage_class(tmp_path):
    code = _translate(tmp_path, _kernel("subgroupBarrier();", _DECLARATIONS))
    assert (
        "sub_group_barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE | "
        "CLK_IMAGE_MEM_FENCE, memory_scope_sub_group);" in _flat(code)
    )
    _compiles(tmp_path, code)
