"""Compute helpers that read a subgroup built-in value or the workgroup size, in WGSL output.

GLSL reads ``gl_SubgroupSize``, ``gl_SubgroupInvocationID``, ``gl_SubgroupID``, ``gl_NumSubgroups`` and
``gl_WorkGroupSize`` anywhere in a compute stage, helpers included. WGSL delivers the subgroup values only as
entry-point parameters (``@builtin(subgroup_size)``, ``subgroup_invocation_id``, ``subgroup_id``, ``num_subgroups``;
WGSL section 13.3.1.1) and has no workgroup-size value, which the entry point writes as its ``@workgroup_size``
literal. A helper's read was refused ("pass builtin values through entry-point parameters instead");
``semantics.builtin_input_reads`` now passes the values to the helpers that read them, as it does for Metal.
"""

from __future__ import annotations

import re

import pytest

import crosstl
from tools.coverage import validators

BUILTINS = {
    "gl_SubgroupSize": "subgroup_size",
    "gl_SubgroupInvocationID": "subgroup_invocation_id",
    "gl_SubgroupID": "subgroup_id",
    "gl_NumSubgroups": "num_subgroups",
}

HELPER = """shader HelperSubgroup {{
    compute {{
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        float builtin_value() {{
            return float({builtin});
        }}
        void main() {{
            uint i = gl_GlobalInvocationID.x;
            outp[i] = builtin_value();
        }}
    }}
}}
"""

# The lane reaches the store through a second helper, and the entry point reads it too.
NESTED = """shader NestedSubgroup {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer uint* outp;
        uint lane() { return gl_SubgroupInvocationID; }
        uint slot() { return gl_SubgroupID * gl_SubgroupSize + lane(); }
        void main() {
            outp[gl_GlobalInvocationID.x] = slot() + gl_SubgroupInvocationID * 0u;
        }
    }
}
"""


def _translate(tmp_path, source):
    path = tmp_path / "shader.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend="wgsl")


def _validate(code):
    """Check ``code`` as the coverage system does (naga without ``enable subgroups;``, and Tint where installed)."""
    if not validators.command("naga"):
        return
    verdict = validators.validate("wgsl", code)
    assert verdict.accepted, verdict.log + code


@pytest.mark.parametrize("builtin, wgsl_name", sorted(BUILTINS.items()))
def test_helper_reads_the_subgroup_value_from_an_entry_point_parameter(
    tmp_path, builtin, wgsl_name
):
    code = _translate(tmp_path, HELPER.format(builtin=builtin))
    parameter = f"cgl_{builtin[3:]}"
    assert re.search(rf"@builtin\({wgsl_name}\) {parameter}: u32", code), code
    assert re.search(rf"fn builtin_value\({parameter}_\w*: u32\) -> f32", code), code
    assert f"builtin_value({parameter})" in code
    assert not re.search(rf"\b{builtin}\b", code)
    _validate(code)


def test_helpers_pass_the_subgroup_values_on_to_the_helpers_they_call(tmp_path):
    code = _translate(tmp_path, NESTED)
    for builtin, wgsl_name in BUILTINS.items():
        if builtin != "gl_NumSubgroups":
            assert f"@builtin({wgsl_name})" in code, code
    assert not re.search(r"\bgl_\w+", code)
    assert "@builtin(num_subgroups)" not in code
    _validate(code)


def test_helper_reads_the_workgroup_size_from_the_entry_point(tmp_path):
    # WGSL has no workgroup-size built-in value: the entry point writes its @workgroup_size as a vec3<u32> local,
    # and passes it to the helper as it passes the subgroup values.
    code = _translate(tmp_path, HELPER.format(builtin="gl_WorkGroupSize.x"))
    assert "@workgroup_size(64, 1, 1)" in code
    assert re.search(
        r"var cgl_WorkGroupSize: vec3<u32> = vec3<u32>\(vec3<u32>\(64u, 1u, 1u\)\);",
        code,
    ), code
    assert re.search(
        r"fn builtin_value\(cgl_WorkGroupSize_\w*: vec3<u32>\) -> f32", code
    )
    assert "builtin_value(cgl_WorkGroupSize)" in code
    assert not re.search(r"\bgl_\w+", code)
    _validate(code)


WAVES = """shader HelperWaves {
    bool first() { return WaveIsFirstLane(); }
    uint lanes() { return WaveGetLaneIndex() + WaveGetLaneCount(); }
    float quad(float x, int lane) { return QuadReadLaneAt(x, lane) + QuadReadLaneAt(x, 1); }
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer float* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            outp[i] = quad(outp[i], 2) + float(lanes()) + (first() ? 1.0 : 0.0);
        }
    }
}
"""


def test_a_helper_reads_the_lane_through_wave_operations(tmp_path):
    code = _translate(tmp_path, WAVES)
    lane = r"cgl_SubgroupInvocationID\w*"
    assert re.search(rf"subgroupBroadcastFirst\({lane}\) == {lane}", code), code
    assert re.search(rf"return \(?{lane} \+ cgl_SubgroupSize\w*\)?;", code), code
    shuffle = (
        rf"subgroupShuffle\(x, \(\({lane} & 4294967292u\) \| \(u32\(lane\) & 3u\)\)\)"
    )
    assert re.search(shuffle, code), code
    assert "quadBroadcast(x, 1u)" in code
    _validate(code)


CUDA = """__device__ unsigned int flat() {
    return threadIdx.x + blockDim.x * threadIdx.y;
}
extern "C" __global__ void probe(unsigned int* outp) { outp[blockIdx.x] = flat(); }
"""


def test_a_cuda_helper_reads_the_block_size(tmp_path):
    """A kernel is a function-form entry: its size parameter became an argument without a built-in."""
    path = tmp_path / "kernel.cu"
    path.write_text(CUDA)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    entry = re.search(r"fn compute_main\((.*)\) \{", code)
    assert entry is not None, code
    assert all(
        "@builtin(" in parameter for parameter in entry.group(1).split(", ")
    ), code
    size = r"vec3<u32>\(crossgl_workgroup_size_x, crossgl_workgroup_size_y, crossgl_workgroup_size_z\)"
    assert re.search(size, code), code


def test_an_entry_point_and_its_helper_both_read_the_lane(tmp_path):
    path = tmp_path / "kernel.metal"
    path.write_text(
        "#include <metal_stdlib>\nusing namespace metal;\n"
        "int chosen(int v) { return simd_is_first() ? v : 0; }\n"
        "kernel void k(device int* o [[buffer(0)]]) {\n"
        "    o[0] = simd_is_first() ? 1 : 0;\n"
        "    o[1] = chosen(2);\n"
        "    o[2] = quad_max(o[0]);\n"
        "}\n"
    )
    wgsl = crosstl.translate(str(path), backend="wgsl")
    (parameter,) = re.findall(r"@builtin\(subgroup_invocation_id\) (\w+): u32", wgsl)
    assert re.search(rf"subgroupBroadcastFirst\({parameter}\) == {parameter}\b", wgsl)
    if validators.available("wgsl"):
        result = validators.validate("wgsl", wgsl, "compute")
        assert result.accepted, result.log
