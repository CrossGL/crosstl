"""Sums, minima and reads across a subgroup of 64-bit numbers, for targets whose subgroups reduce 32-bit ones.

lavapipe's subgroups have eight lanes, so one workgroup of eight is one subgroup.
"""

import functools
import math

import pytest

from tools.coverage import validators

from .double_values import values

HEADER = """
#version 450
#extension GL_ARB_gpu_shader_int64 : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_ballot : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_KHR_shader_subgroup_rotate : require
#extension GL_NV_shader_subgroup_partitioned : require
#extension GL_EXT_shader_subgroup_extended_types_int64 : require
layout(local_size_x = 8) in;
layout(std430, binding = 0) buffer A { TYPE a[]; };
layout(std430, binding = 1) buffer B { TYPE o[]; };
void main() {
    uint i = gl_LocalInvocationID.x;
    TYPE x = a[i];
    BODY
}
"""
SIGNED = [5, -(2**40), 2**62, -7, 2**33 + 1, -(2**62), 12, 2**62 + 2**61]
UNSIGNED = [5, 2**40, 2**63, 7, 2**33 + 1, 2**63 + 9, 12, 2**64 - 3]
DOUBLES = [0.1, -1e300, 2.5e-310, 3.0, 1e300, -0.7, 1e17, 1.0]
CASES = [
    ("int64_t", "q", SIGNED),
    ("uint64_t", "Q", UNSIGNED),
    ("double", "d", DOUBLES),
]
TARGETS = ["metal", "wgsl", "gles", "opengl"]


def _wrapped(kind, value):
    if kind == "d":
        return value
    value &= 2**64 - 1
    return value - 2**64 if kind == "q" and value >> 63 else value


def _run(tmp_path, target, type_name, kind, items, body, count=8):
    if not validators.available("wgsl" if target == "wgsl" else "glsl"):
        pytest.skip("no compiler for the output")
    source = HEADER.lstrip().replace("TYPE", type_name).replace("BODY", body)
    empty = 0.0 if kind == "d" else 0
    buffers = [(kind, items), (kind, [empty] * count)]
    found = values(tmp_path, source, target, buffers, 1, ".comp", group_size=8)
    return list(found[1])


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("type_name, kind, items", CASES, ids=[c[0] for c in CASES])
def test_reductions(tmp_path, target, type_name, kind, items):
    body = """
    TYPE sum = subgroupAdd(x), product = subgroupMul(x);
    TYPE least = subgroupMin(x), most = subgroupMax(x);
    if (i == 0) { o[0] = sum; o[1] = product; o[2] = least; o[3] = most; }
    if ((i & 1u) == 1u) { TYPE odd = subgroupAdd(x); if (i == 3) o[4] = odd; }
    """.replace("TYPE", type_name)
    found = _run(tmp_path, target, type_name, kind, items, body)
    start = 0.0 if kind == "d" else 0
    expected = [sum(items, start), math.prod(items), min(items), max(items)]
    expected.append(sum(items[1::2], start))
    if kind == "d" and target == "opengl":
        # The driver adds the doubles, in an order of its own.
        found, expected = found[2:4], expected[2:4]
    assert found[: len(expected)] == [_wrapped(kind, item) for item in expected]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("type_name, kind, items", CASES, ids=[c[0] for c in CASES])
def test_scans(tmp_path, target, type_name, kind, items):
    body = """
    o[i] = subgroupExclusiveAdd(x);
    o[8 + i] = subgroupInclusiveAdd(x);
    o[16 + i] = subgroupInclusiveMin(x);
    """
    found = _run(tmp_path, target, type_name, kind, items, body, 24)
    start = 0.0 if kind == "d" else 0
    before = [functools.reduce(lambda a, b: a + b, items[:n], start) for n in range(9)]
    expected = [_wrapped(kind, item) for item in [*before[:8], *before[1:]]]
    expected += [min(items[: n + 1]) for n in range(8)]
    # The driver adds doubles in an order of its own.
    skipped = 16 if kind == "d" and target == "opengl" else 0
    assert found[skipped:] == expected[skipped:]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("type_name, kind, items", CASES, ids=[c[0] for c in CASES])
def test_reads_of_another_lane(tmp_path, target, type_name, kind, items):
    body = """
    TYPE other = subgroupShuffle(x, i ^ 5u), first = subgroupBroadcastFirst(x);
    o[i] = i < 4 ? other : first;
    """.replace("TYPE", type_name)
    found = _run(tmp_path, target, type_name, kind, items, body)
    assert found == [items[lane ^ 5] for lane in range(4)] + [items[0]] * 4


@pytest.mark.parametrize("target", TARGETS)
def test_vectors_and_bits(tmp_path, target):
    body = """
    u64vec2 sum = subgroupAdd(u64vec2(x, uint64_t(i))), any = subgroupOr(u64vec2(x, x >> 1));
    if (i == 0) { o[0] = sum.x; o[1] = sum.y; o[2] = any.x; o[3] = any.y; }
    """
    found = _run(tmp_path, target, "uint64_t", "Q", UNSIGNED, body, 4)
    bits = functools.reduce(lambda a, b: a | b, UNSIGNED)
    halves = functools.reduce(lambda a, b: a | b, [item >> 1 for item in UNSIGNED])
    assert found == [sum(UNSIGNED) % 2**64, 28, bits, halves]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("type_name, kind, items", CASES, ids=[c[0] for c in CASES])
def test_rotations_and_partitions(tmp_path, target, type_name, kind, items):
    body = """
    TYPE turned = subgroupRotate(x, 3u);
    TYPE paired = subgroupClusteredRotate(x, 1u, 4u);
    TYPE least = subgroupPartitionedMinNV(x, subgroupPartitionNV(i % 3u));
    o[i] = turned; o[8 + i] = paired; o[16 + i] = least;
    """.replace("TYPE", type_name)
    found = _run(tmp_path, target, type_name, kind, items, body, 24)
    assert found[:8] == [items[(n + 3) % 8] for n in range(8)]
    assert found[8:16] == [items[(n & ~3) | ((n + 1) & 3)] for n in range(8)]
    assert found[16:] == [min(items[n % 3 :: 3]) for n in range(8)]
