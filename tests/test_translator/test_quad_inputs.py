"""Metal's quads of threads in the targets that have only subgroups."""

import pytest

import crosstl
from crosstl.translator.codegen.directx_codegen import HLSLCodeGen
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

KERNEL = """
#include <metal_stdlib>
using namespace metal;
float add(float value, ushort lane) { return quad_sum(value) + lane; }
kernel void go(const device float* s [[buffer(0)]], device float* d [[buffer(1)]],
               uint quad [[quadgroup_index_in_threadgroup]], ushort lane [[thread_index_in_quadgroup]]) {
  float x = s[quad * 4 + lane];
  d[quad * 4 + lane] = add(x, lane);
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "quads.metal"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


# Four quads in one group, and two subgroups of lavapipe.
GROUP = """shader Quads {
  StructuredBuffer<float> s @register(t0);
  RWStructuredBuffer<float> d @register(u1);
  compute {
    layout(local_size_x = 16) in;
    void main(uint quad @gl_QuadGroupID, uint lane @gl_QuadGroupInvocationID) {
      float sum = BODY;
      d[quad * 4u + lane] = sum;
    }
  }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("sums", [True, False])
def test_each_quad_has_its_own_number_and_sum(tmp_path, sums, target):
    value = "s[quad * 4u + lane]"
    body = f"QuadActiveSum({value})" if sums else value
    values = [float(2**index) for index in range(16)]
    buffers = [("f", values), ("f", [0.0] * 16)]
    source = GROUP.replace("BODY", body)
    _read, written = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cgl")
    bases = [index - index % 4 for index in range(16)]
    expected = [sum(values[base : base + 4]) for base in bases] if sums else values
    assert [*written] == expected


@pytest.mark.parametrize(
    "target",
    ["directx", "vulkan", "wgsl", "slang", "rust", "opencl", "mojo", "cuda", "hip"],
)
def test_a_quad_is_four_lanes_of_a_subgroup(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    assert "QuadGroup" not in code


@pytest.mark.parametrize("target", ["vulkan", "wgsl", "slang", "opencl", "cuda"])
def test_a_kernel_without_lane_operations_needs_no_subgroups(tmp_path, target):
    source = KERNEL.replace("quad_sum(value)", "value")
    code = _translate(tmp_path, source, target).lower()
    assert "subgroup" not in code.replace("subgroups", "") and "wave" not in code


@pytest.mark.parametrize(
    "generator, index",
    [
        (
            HLSLCodeGen(
                software_subgroup_width=32,
                relative_wave_shuffle_out_of_range="self",
            ),
            "SV_GroupIndex",
        ),
        (GLSLCodeGen(software_subgroup_width=32), "gl_LocalInvocationIndex"),
    ],
)
def test_software_subgroups_keep_quads_of_threads_that_follow_each_other(
    generator, index
):
    program = GROUP.replace("BODY", "QuadActiveSum(s[quad * 4u + lane])")
    code = generator.generate_stage(crosstl.translator.parse(program), "compute")
    assert index in code and "Wave" not in code and "gl_Subgroup" not in code
