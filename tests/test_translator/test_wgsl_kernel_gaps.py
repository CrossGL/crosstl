"""Constructs of real Metal compute kernels that WGSL output refused or wrote wrongly."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
ABSOLUTE = """kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    out[i] = max(0.0f, 1.0f - fabs(out[i]));
}
"""
CHOICE = """kernel void k(device int* out [[buffer(0)]], device const float* in [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
    float highest = simd_max(in[i]);
    out[i] = simd_max(select(-1, int(i), in[i] == highest));
}
"""
HIDDEN_NAME = """kernel void first(device float* out [[buffer(0)]], device const float* x [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) { out[i] = x[i]; }
kernel void second(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    float2 x = float2(out[i]);
    x.y = 3.0f;
    x *= 2.0f;
    out[i] = x.x + x.y;
}
"""
LOCAL_SIZE = """kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    const uint size = 8;
    threadgroup float tile[size];
    tile[i % size] = out[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    out[i] = tile[0];
}
"""
SHARED_BINDING = """struct A { float3 v; int n; };
struct B { int n; float3 v; };
kernel void first(constant A& args [[buffer(0)]], device float* out [[buffer(1)]]) { out[0] = args.v.y; }
kernel void second(constant A& args [[buffer(0)]], device float* out [[buffer(1)]]) { out[0] = args.v.x; }
kernel void third(constant B& args [[buffer(0)]], device float* out [[buffer(1)]]) { out[0] = args.v.z; }
"""


@pytest.mark.parametrize(
    ("source", "expected"),
    (
        (ABSOLUTE, r"1\.0 - abs\("),
        (CHOICE, r"subgroupMax\(select\("),
        (LOCAL_SIZE, r"var<workgroup> tile: array<f32, 8>;"),
        (HIDDEN_NAME, r"x\.y = 3\.0"),
        (
            SHARED_BINDING,
            r"(?s)@binding\(0\)\nvar<uniform>.*@binding\(0\)\nvar<uniform>",
        ),
    ),
)
def test_the_kernels_are_valid_wgsl(tmp_path, source, expected):
    path = tmp_path / "in.metal"
    path.write_text(HEADER + source, encoding="utf-8")
    code = crosstl.translate(str(path), "wgsl", format_output=False)
    assert re.search(expected, code), code
    if shutil.which("naga") is None:
        pytest.skip("naga is not installed")
    module = tmp_path / "out.wgsl"
    # naga implements the subgroup functions but does not know the directive that enables them.
    module.write_text(code.replace("enable subgroups;", ""), encoding="utf-8")
    result = subprocess.run(["naga", str(module)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr + code
