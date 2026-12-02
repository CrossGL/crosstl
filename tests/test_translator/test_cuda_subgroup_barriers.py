"""CUDA and HIP output of the CrossGL subgroup barriers (GL_KHR_shader_subgroup_basic, Metal simdgroup_barrier).

A CUDA subgroup is the warp: the control barriers become ``__syncwarp(__activemask())``, which waits for the active
threads and orders their memory, and the subgroup fences ``__threadfence_block()``, CUDA's narrowest fence. HIP
output waits with its 32-lane warp's ``__syncwarp`` helper, fenced at wavefront scope around
``__builtin_amdgcn_wave_barrier``.
"""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.refusals import TranslationRefusal

BACKENDS = ["cuda", "hip"]

PROGRAM = """
shader Probe {
    compute {
        layout(local_size_x = 64, local_size_y = 1, local_size_z = 1) in;
        buffer uint* outp;
        void main() {
            subgroupBarrier();
            subgroupExecutionBarrier();
            subgroupMemoryBarrier();
            subgroupMemoryBarrierBuffer();
            subgroupMemoryBarrierShared();
            subgroupMemoryBarrierImage();
            outp[gl_GlobalInvocationID.x] = 1u;
        }
    }
}
"""

EXPECTED_BODY = {
    "cuda": [
        "__syncwarp(__activemask());",
        "__syncwarp(__activemask());",
        "__threadfence_block();",
        "__threadfence_block();",
        "__threadfence_block();",
        "__threadfence_block();",
    ],
    "hip": [
        "cgl_cuda_syncwarp();",
        "cgl_cuda_syncwarp();",
        "__threadfence_block();",
        "__threadfence_block();",
        "__threadfence_block();",
        "__threadfence_block();",
    ],
}


def _translate(tmp_path, backend, source=PROGRAM, name="probe.cgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _barrier_lines(code):
    return [
        line.strip()
        for line in code.splitlines()
        if line.strip()
        in {
            "__syncwarp(__activemask());",
            "cgl_cuda_syncwarp();",
            "__threadfence_block();",
        }
    ]


def _compile(tmp_path, code, backend):
    """Compile ``code`` with the target's own compiler when it is installed."""
    if backend == "cuda" and shutil.which("nvcc"):
        (tmp_path / "out.cu").write_text(code)
        command = [shutil.which("nvcc"), "-std=c++17", "-arch=sm_80", "-c", "out.cu"]
    elif backend == "hip" and shutil.which("hipcc"):
        (tmp_path / "out.hip").write_text(code)
        command = [
            shutil.which("hipcc"),
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            "out.hip",
        ]
    else:
        return
    result = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("backend", BACKENDS)
def test_subgroup_barriers_lower_to_warp_barriers_and_block_fences(tmp_path, backend):
    code = _translate(tmp_path, backend)
    assert _barrier_lines(code) == EXPECTED_BODY[backend]
    assert "subgroupBarrier" not in code
    assert "subgroupMemoryBarrier" not in code
    if backend == "hip":
        # The HIP warp barrier is a wavefront barrier between a release and an acquire fence.
        assert '__builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");' in code
        assert "__builtin_amdgcn_wave_barrier();" in code
        assert '__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");' in code
    _compile(tmp_path, code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_subgroup_barrier_with_an_argument_is_refused(tmp_path, backend):
    source = PROGRAM.replace("subgroupBarrier();", "subgroupBarrier(1u);")
    with pytest.raises(TranslationRefusal, match="subgroupBarrier"):
        _translate(tmp_path, backend, source)


@pytest.mark.parametrize("backend", BACKENDS)
def test_glsl_subgroup_barriers_reach_cuda_and_hip(tmp_path, backend):
    source = """#version 450
#extension GL_KHR_shader_subgroup_basic : require
layout(local_size_x = 64) in;
layout(std430, binding = 0) buffer B { uint outp[]; };
void main() {
    subgroupBarrier();
    subgroupMemoryBarrierShared();
    outp[gl_GlobalInvocationID.x] = 1u;
}
"""
    code = _translate(tmp_path, backend, source, "probe.comp")
    assert _barrier_lines(code) == [EXPECTED_BODY[backend][0], "__threadfence_block();"]
    _compile(tmp_path, code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_metal_simdgroup_barriers_reach_cuda_and_hip(tmp_path, backend):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void k(device uint* outp [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    simdgroup_barrier(mem_flags::mem_none);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    outp[i] = 1u;
}
"""
    code = _translate(tmp_path, backend, source, "probe.metal")
    assert _barrier_lines(code) == [EXPECTED_BODY[backend][0]] * 2
    _compile(tmp_path, code, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_program_function_named_like_a_subgroup_barrier_is_called(tmp_path, backend):
    source = PROGRAM.replace(
        "buffer uint* outp;",
        "buffer uint* outp;\n        void subgroupMemoryBarrier() { }",
    )
    code = _translate(tmp_path, backend, source)
    assert "subgroupMemoryBarrier();" in code
