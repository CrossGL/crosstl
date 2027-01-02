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


@pytest.mark.parametrize(
    "outer, inner, helper",
    [
        ("uint", "uint64_t", False),
        ("uint64_t", "uint", True),
        ("uint64_t", "auto", True),
    ],
)
def test_a_lane_read_uses_the_outer_binding_in_a_local_initializer(
    outer, inner, helper
):
    program = parse(f"""shader S {{
        {outer} f({outer} x) {{
            if (x != 0u) {{
                {inner} x = WaveReadLaneAt(x, 0u);
                return x;
            }}
            return 0u;
        }}
    }}""")
    move_wide_lanes_as_words(program, "opengl")
    (initial,) = (
        node.initial_value
        for node in program.functions[-1].body.walk()
        if isinstance(node, A.VariableNode)
    )
    if helper:
        assert isinstance(initial, A.FunctionCallNode)
        assert program.functions[0].name == "crossgl_WaveReadLaneAt_uint64_t"
    else:
        assert isinstance(initial, A.WaveOpNode)
        assert len(program.functions) == 1


@pytest.mark.parametrize("expression", ["WaveReadLaneAt(x, 0u)", "WaveActiveSum(x)"])
def test_narrow_wave_operands_do_not_need_a_search_for_helper_names(
    monkeypatch, expression
):
    from crosstl.translator.semantics.wide_wave_reductions import lower_wide_waves

    program = parse(f"shader K {{ uint f(uint x) {{ return {expression}; }} }}")
    visits = []
    walk = A.ShaderNode.walk

    def counted(node):
        visits.append(node)
        yield from walk(node)

    monkeypatch.setattr(A.ShaderNode, "walk", counted)
    lower_wide_waves(program, "opengl")
    assert visits == [program]
    assert len(program.functions) == 1


def test_generated_read_helpers_avoid_names_declared_after_the_call():
    program = parse("""shader K {
        uint64_t f(uint64_t x) { return WaveReadLaneAt(x, 0u); }
        uint crossgl_WaveReadLaneAt_uint64_t(uint a) { return a; }
    }""")
    assert move_wide_lanes_as_words(program, "opengl") == 1
    generated, caller, user = program.functions
    assert user.name == "crossgl_WaveReadLaneAt_uint64_t"
    assert generated.name.startswith(user.name + "_")
    (call,) = (
        node for node in caller.body.walk() if isinstance(node, A.FunctionCallNode)
    )
    assert call.function.name == generated.name


@pytest.mark.parametrize("target", ["opengl", "wgsl"])
def test_a_64_bit_lane_read_can_initialize_a_narrower_local(tmp_path, target):
    from tests.kernel_value_helpers import kernel_values

    source = """shader Shuffle {
        compute {
            layout(local_size_x = 8, local_size_y = 1, local_size_z = 1) in;
            buffer uint64_t* src;
            buffer uint64_t* dst;
            void main() {
                uint i = gl_LocalInvocationID.x;
                uint64_t x = src[i];
                if (x != 0u) {
                    uint x = WaveReadLaneAt(x, 2u);
                    dst[i] = x;
                }
            }
        }
    }"""
    inputs = [1, 2, 2**55 + 34, 50, 81, 44, 692, 847, 5]
    result = kernel_values(
        tmp_path,
        source,
        target,
        [("Q", inputs), ("Q", [0] * 8 + [73])],
        1,
        suffix=".cgl",
    )
    assert result == [inputs, [34] * 8 + [73]]
