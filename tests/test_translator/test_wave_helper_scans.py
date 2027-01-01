"""The late wave passes share a scan until a pass creates more wave operations."""

import pickle

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.semantics.logical_wave_operations import (
    write_logical_wave_operations,
)
from crosstl.translator.semantics.partitioned_waves import (
    lower_partitioned_wave_operations,
)
from crosstl.translator.semantics.subgroup_rotations import lower_wave_rotations
from crosstl.translator.semantics.wave_operation_helpers import lower_wave_helpers
from crosstl.translator.semantics.wide_lane_moves import move_wide_lanes_as_words


@pytest.mark.parametrize("target", ["opengl", "wgsl", "directx", "metal", "slang"])
@pytest.mark.parametrize("value", ["WaveActiveSum(x)", "x"])
def test_wave_helpers_share_a_search(monkeypatch, target, value):
    program = parse(f"shader S {{ uint f(uint x) {{ return {value}; }} }}")
    seen = []
    walk = A.ShaderNode.walk

    def counted(node):
        seen.append(node)
        yield from walk(node)

    monkeypatch.setattr(A.ShaderNode, "walk", counted)
    lower_wave_helpers(program, target)
    assert seen == [program]


@pytest.mark.parametrize(
    "target, body",
    [
        ("opengl", "uint64_t f(uint64_t x) { return WaveRotate(x, 1u); }"),
        ("wgsl", "double f(double x) { return WaveRotate(x, 3u); }"),
        (
            "wgsl",
            "uint64_t f(uint64_t x, uvec4 m) { return WaveMultiPrefixSum(x, m); }",
        ),
        ("metal", "int64_t f(int64_t x, uvec4 m) { return WaveMultiSum(x, m); }"),
        ("slang", "bool f(bool x) { return WaveActiveBitAnd(x); }"),
    ],
)
def test_new_helper_operations_reach_the_following_passes(target, body):
    source = f"shader S {{ {body} }}"
    original = parse(source)
    together = parse(source)
    lower_partitioned_wave_operations(original, target)
    lower_wave_rotations(original, target)
    write_logical_wave_operations(original, target)
    move_wide_lanes_as_words(original, target)
    lower_wave_helpers(together, target)
    assert pickle.dumps(together) == pickle.dumps(original)
    if target == "slang":
        assert any(
            isinstance(node, A.BinaryOpNode) and node.operator == "!="
            for node in together.walk()
        )
    elif target in ("opengl", "wgsl"):
        assert any(
            function.name.startswith("crossgl_WaveReadLaneAt_")
            for function in together.functions
        )
    else:
        assert len(together.functions) > 1
