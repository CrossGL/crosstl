"""Initial values of workgroup variables, which most languages do not have."""

import re

import pytest

import crosstl
from crosstl.translator.semantics.workgroup_initializers import (
    WorkgroupInitializerError,
)
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

TARGETS = "directx opengl vulkan wgsl slang cuda hip opencl rust mojo metal".split()
OTHERS = [target for target in TARGETS if target != "metal"]
ZEROED = """
#include <metal_stdlib>
using namespace metal;
kernel void sums(const device float* in [[buffer(0)]], device float* out [[buffer(1)]],
                 uint lane [[thread_index_in_threadgroup]], uint3 at [[threadgroup_position_in_grid]]) {
    threadgroup float parts[4] = {0};
    threadgroup float total[2] = {0.0f, 0.0f};
    if (lane == 0) {
        for (int i = 0; i < 4; i++) { parts[i] = in[4 * at.x + i]; }
        total[0] = 0;
        total[1] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) { for (int i = 0; i < 4; i++) { total[0] += parts[i]; total[1] *= parts[i]; } }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[2 * at.x] = total[0];
    out[2 * at.x + 1] = total[1];
}
"""


def translate(tmp_path, source, target, suffix=".metal"):
    path = tmp_path / f"source{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_shared_memory_that_metal_declares_as_zero(tmp_path, target):
    buffers = [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]), ("f", [9.0] * 4)]
    _in, out = kernel_values(tmp_path, ZEROED, target, buffers, 2)
    assert out == [10.0, 24.0, 26.0, 1680.0]


@pytest.mark.parametrize(
    "target, declaration",
    [
        ("cuda", r"__shared__ float parts\[4\];"),
        ("hip", r"__shared__ float parts\[4\];"),
        ("opencl", r"__?local float parts\[4\];"),
        ("mojo", r"parts = stack_allocation\["),
        ("metal", r"threadgroup float parts\[4\];"),
    ],
)
def test_such_memory_stays_shared(tmp_path, target, declaration):
    code = translate(tmp_path, ZEROED, target)
    assert re.search(declaration, code), code
    if target in ("cuda", "opencl") and validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log[:500]


@pytest.mark.parametrize("value", ["3.0f", "in[lane]"])
@pytest.mark.parametrize("target", OTHERS)
def test_another_initial_value_is_refused(tmp_path, target, value):
    source = ZEROED.replace(
        "threadgroup float parts[4]",
        f"threadgroup float start = {value};\n    threadgroup float parts[4]",
    )
    with pytest.raises(WorkgroupInitializerError, match="'start' has an initial value"):
        translate(tmp_path, source, target)


HLSL = """
groupshared uint counter = 5;
RWStructuredBuffer<uint> o : register(u0);
[numthreads(4, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint lane : SV_GroupIndex) {
    if (lane == 0) { counter = 2; }
    GroupMemoryBarrierWithGroupSync();
    o[id.x] = counter + lane;
}
"""


@pytest.mark.parametrize("target", [t for t in TARGETS if t != "mojo"])
def test_hlsl_ignores_the_initial_value(tmp_path, target):
    """DXC: "Initializer of external global will be ignored"."""
    code = translate(tmp_path, HLSL, target, ".hlsl")
    assert not re.search(r"counter\w*\s*=\s*5", code)
    if target in VALUE_TARGETS:
        (values,) = kernel_values(tmp_path, HLSL, target, [("I", [9] * 4)], 1, ".hlsl")
        assert values == [2, 3, 4, 5]


GLSL = """#version 450
#extension GL_EXT_null_initializer : enable
layout(local_size_x = 4) in;
layout(std430, binding = 0) buffer Result { uint o[]; };
struct Pair { float a; uint b[3]; };
shared Pair pair = { };
shared uint counts[4] = { };
shared uint total = { };
void main() {
    counts[gl_LocalInvocationIndex] += 2u + gl_LocalInvocationIndex;
    atomicAdd(total, 1u);
    barrier();
    o[gl_LocalInvocationIndex] = counts[3u - gl_LocalInvocationIndex] + pair.b[1] + total;
}
"""


@pytest.mark.parametrize("target", OTHERS)
def test_the_null_initializer_of_glsl(tmp_path, target):
    """WGSL starts every workgroup with zeros."""
    if target not in ("opengl", "wgsl"):
        with pytest.raises(WorkgroupInitializerError):
            translate(tmp_path, GLSL, target, ".comp")
        return
    code = translate(tmp_path, GLSL, target, ".comp")
    assert len(re.findall(r"shared .* = \{\};", code)) == 3 * (target == "opengl")
    if target == "wgsl":
        (values,) = kernel_values(tmp_path, GLSL, target, [("I", [9] * 4)], 1, ".comp")
        assert values == [9, 8, 7, 6]
    elif validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log[:500]
