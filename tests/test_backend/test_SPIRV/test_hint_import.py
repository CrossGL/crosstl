"""Effects whose values nobody reads, hints, the shader clock and the partitioned subgroup operations."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.SPIRV.ray_tracing_import import SpirvInstructionUnsupportedError
from tests.test_translator.test_memory_views import _results

HEAD = "#version 450\nlayout(set = 0, binding = 0) buffer B { uint b[]; };\n"


def _module(tmp_path, source, stage="comp"):
    if not shutil.which("glslangValidator"):
        pytest.skip("glslangValidator is not installed")
    path = tmp_path / f"source.{stage}"
    path.write_text(source)
    module = tmp_path / "source.spv"
    subprocess.run(
        ["glslangValidator", "--target-env", "vulkan1.1", str(path), "-o", str(module)],
        check=True,
        capture_output=True,
    )
    return module


def _crossgl(module, target="cgl"):
    return crosstl.translate(str(module), target, format_output=False)


def test_an_effect_stays_when_only_an_unread_value_uses_it(tmp_path):
    if not shutil.which("spirv-dis"):
        pytest.skip("spirv-dis is not installed")
    source = HEAD + """
uint next() { b[2]++; return b[2]; }
void main() {
    next() + 1u;
    atomicAdd(b[1], 5u) * 2u;
    b[0] = 1u;
}
"""
    module = _module(tmp_path, source)
    text = subprocess.run(
        ["spirv-dis", str(module)], check=True, capture_output=True, text=True
    ).stdout
    [words] = _results(tmp_path, "vulkan", text, ".spvasm", [[0, 10, 20]])
    assert words == [1, 15, 21]


def test_assumptions_and_expectations_change_no_value(tmp_path):
    source = (
        HEAD.replace("layout", "#extension GL_EXT_expect_assume : require\nlayout", 1)
        + """
void main() {
    if (b[1] > 1u) assumeEXT(b[1] > 2u);
    assumeEXT(atomicAdd(b[3], 1u) == 1u);
    b[0] = expectEXT(b[2], 3u) * 2u;
}
"""
    )
    module = _module(tmp_path, source)
    for path in (tmp_path / "source.comp", module):
        crossgl = _crossgl(path)
        assert "assumeEXT(" not in crossgl and "expectEXT(" not in crossgl
        assert "tomicAdd(" in crossgl or "InterlockedAdd(" in crossgl
    [words] = _results(tmp_path, "vulkan", source, ".comp", [[0, 5, 21, 1]])
    assert words == [42, 5, 21, 2]


def test_the_clock_and_ballots(tmp_path):
    source = (
        HEAD.replace(
            "layout",
            "#extension GL_ARB_gpu_shader_int64 : require\n"
            "#extension GL_EXT_shader_realtime_clock : require\n"
            "#extension GL_ARB_shader_clock : require\n"
            "#extension GL_ARB_shader_ballot : require\nlayout",
            1,
        )
        + """
void main() {
    uvec2 a = clock2x32ARB();
    uint64_t c = clockRealtimeEXT();
    b[0] = a.x + uint(c - c) + uint(ballotARB(b[1] > 2u));
    b[1] = readFirstInvocationARB(b[2]) + readInvocationARB(b[3], b[4]);
}
"""
    )
    crossgl = _crossgl(_module(tmp_path, source))
    assert crossgl.count("clock2x32ARB()") == 1
    # A clock read twice may give two values.
    assert crossgl.count("clockRealtimeEXT()") == 1
    assert "subgroupBallot(" in crossgl and "subgroupBroadcastFirst(" in crossgl
    assert "WaveReadLaneAt(" in crossgl


def test_the_helper_state(tmp_path):
    source = """#version 450
#extension GL_EXT_demote_to_helper_invocation : require
layout(location = 0) in vec4 i;
layout(location = 0) out vec4 c;
void main() {
    if (i.x < 0.0) demote;
    c = helperInvocationEXT() ? i : i.yxzw;
}
"""
    module = _module(tmp_path, source, "frag")
    assert "IsHelperLane()" in _crossgl(module, "directx")


PARTITIONED = """#version 450
#extension GL_NV_shader_subgroup_partitioned : require
#extension GL_KHR_shader_subgroup_basic : require
layout(set = 0, binding = 0) buffer B { int b[]; };
void main() {
    uvec4 same = subgroupPartitionNV(b[0]);
    b[1] = subgroupPartitionedAddNV(b[0], same);
    b[2] = subgroupPartitionedInclusiveMaxNV(b[0], same);
    b[3] = subgroupPartitionedExclusiveMulNV(b[0], same);
}
"""


def test_partitioned_operations(tmp_path):
    module = _module(tmp_path, PARTITIONED)
    crossgl = _crossgl(module)
    for name in ("Add", "InclusiveMax", "ExclusiveMul"):
        assert f"subgroupPartitioned{name}NV(" in crossgl
    assert "WaveMultiPrefixProduct(" in _crossgl(module, "directx")


def test_an_unknown_group_operation_is_refused(tmp_path):
    path = tmp_path / "shader.spvasm"
    text = subprocess.run(
        ["spirv-dis", str(_module(tmp_path, PARTITIONED))],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    path.write_text(
        text.replace("PartitionedReduceNV", "Unknown").replace(
            "PartitionedReduceEXT", "Unknown"
        )
    )
    with pytest.raises(SpirvInstructionUnsupportedError, match="group operation"):
        _crossgl(path)
