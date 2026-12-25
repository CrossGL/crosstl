"""Subgroup barriers and signed specialization constants in Slang and WGSL output, and half matrices from floats."""

import shutil
import subprocess

import pytest

import crosstl

SLANGC = shutil.which("slangc")
NAGA = shutil.which("naga")

BARRIERS = """
shader Barriers {
    layout(set = 0, binding = 0) buffer Values { float values[]; };
    compute {
        layout(local_size_x = 4) in;
        void main() {
            values[gl_LocalInvocationIndex] = 1.0;
            subgroupBarrier();
            subgroupExecutionBarrier();
            subgroupMemoryBarrier();
            subgroupMemoryBarrierShared();
            subgroupMemoryBarrierBuffer();
            subgroupMemoryBarrierImage();
        }
    }
}
"""

CONSTANTS = """
#include <metal_stdlib>
using namespace metal;
constant int F [[function_constant(0)]];
constant short H [[function_constant(1)]];
constant uint U [[function_constant(2)]];
constant int D = F * 2;
struct A { %s n; int m; };
kernel void k(constant A& a [[buffer(0)]], device int* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  o[i] = int(a.n * F * H * U) + D;
}
"""

HALF_MATRIX = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device const char* q [[buffer(0)]], device float4* o [[buffer(1)]],
              constant uint& offset [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  device const float4x4* p = (device const float4x4*)(q + offset * i);
  half4x4 t = (half4x4)(p[i]);
  o[i] = float4(t[1]);
}
"""


def _translate(tmp_path, source, target, name):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


def _slangc(tmp_path, code):
    if not SLANGC:
        return
    path = tmp_path / "out.slang"
    path.write_text(code, encoding="utf-8")
    result = subprocess.run(
        [SLANGC, str(path), "-target", "spirv", "-o", str(tmp_path / "out.spv")],
        capture_output=True,
        text=True,
        check=False,
    )
    assert "error" not in result.stderr + result.stdout, result.stderr


def test_slang_writes_subgroup_barriers_as_wave_barriers(tmp_path):
    code = _translate(tmp_path, BARRIERS, "slang", "barriers.cgl")
    calls = [line.strip() for line in code.splitlines() if "Barrier" in line]
    assert [call for call in calls if call.endswith("();")] == [
        "AllMemoryBarrierWithWaveSync();",
        "GroupMemoryBarrierWithWaveSync();",
        "AllMemoryBarrier();",
        "GroupMemoryBarrier();",
        "DeviceMemoryBarrier();",
        "DeviceMemoryBarrier();",
    ]
    _slangc(tmp_path, code)


def test_wgsl_widens_subgroup_barriers_to_the_workgroup(tmp_path):
    code = _translate(tmp_path, BARRIERS, "wgsl", "barriers.cgl")
    everything = ["storageBarrier();", "textureBarrier();", "workgroupBarrier();"]
    calls = [line.strip() for line in code.splitlines() if line.endswith("Barrier();")]
    assert calls == [
        *everything,
        # A subgroup barrier that orders no memory leaves nothing to wait for.
        *everything,
        "workgroupBarrier();",
        "storageBarrier();",
        "textureBarrier();",
    ]
    if NAGA:
        path = tmp_path / "out.wgsl"
        path.write_text(code, encoding="utf-8")
        subprocess.run([NAGA, str(path)], check=True, capture_output=True)


def test_slang_keeps_signed_constants_out_of_folded_conversions(tmp_path):
    code = _translate(tmp_path, CONSTANTS % "ulong", "slang", "constants.metal")
    assert "* asint(uint(F))" in code
    assert "int16_t(asint(uint(H)))" in code
    assert "+ asint(uint(D))" in code
    # The initializer and the unsigned constant stay compile-time expressions.
    assert "static const int D = F * 2;" in code
    assert "asint(uint(U))" not in code
    _slangc(tmp_path, code)


def test_slang_reads_constants_as_written_without_other_integer_widths(tmp_path):
    source = (CONSTANTS % "int").replace("short H", "int H")
    code = _translate(tmp_path, source, "slang", "constants.metal")
    assert "asint(" not in code
    _slangc(tmp_path, code)


@pytest.mark.parametrize("target", ["wgsl", "vulkan"])
def test_half_matrix_from_a_loaded_float_matrix(tmp_path, target):
    code = _translate(tmp_path, HALF_MATRIX, target, "matrix.metal")
    assert code
    if target == "wgsl" and NAGA:
        path = tmp_path / "out.wgsl"
        path.write_text(code, encoding="utf-8")
        subprocess.run([NAGA, str(path)], check=True, capture_output=True)
