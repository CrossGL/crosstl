"""Compile the same emitted kernel with ROCm and the optional HIP-CPU headers."""

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from crosstl import translate


@pytest.fixture
def kernel(tmp_path):
    source = tmp_path / "scale.cu"
    source.write_text(
        """__global__ void scale(float *x, float *y) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    y[i] = fabsf(x[i]) + 1.0f;
}""",
        encoding="utf-8",
    )
    output = source.with_suffix(".hip")
    output.write_text(
        translate(str(source), backend="hip", format_output=False), encoding="utf-8"
    )
    return output


def test_only_device_headers_depend_on_the_runtime(kernel):
    code = kernel.read_text(encoding="utf-8")
    assert code.startswith("""#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#ifndef __HIP_CPU_RT__
#include <hip/math_functions.h>
#include <hip/device_functions.h>
#endif
#include <hip/hip_fp16.h>
""")
    assert "fabsf(" in code


def test_hipcc_builds_device_kernel(kernel):
    hipcc = shutil.which("hipcc")
    if not hipcc:
        pytest.skip("hipcc is not installed")
    obj = kernel.with_suffix(".o")
    subprocess.run(
        [
            hipcc,
            "-std=c++17",
            "--offload-arch=gfx1100",
            "-c",
            str(kernel),
            "-o",
            str(obj),
        ],
        check=True,
        timeout=60,
    )
    assert obj.stat().st_size > 0


def test_hip_cpu_headers_supply_math_and_launch_builtins(kernel):
    root = os.environ.get("CROSSTL_HIP_CPU_ROOT")
    if not root:
        pytest.skip("set CROSSTL_HIP_CPU_ROOT to the ROCm/HIP-CPU source tree")
    include = Path(root) / "include"
    assert (include / "hip/hip_runtime.h").is_file()
    # Only the runtime may select the CPU branch. Use its actual headers,
    # including the launch API, without defining a target macro ourselves.
    host = kernel.with_suffix(".cpp")
    host.write_text(
        """#include "scale.hip"
#ifndef __HIP_CPU_RT__
#error Expected the HIP CPU runtime
#endif
void launch(float* x, float* y) {
    hipLaunchKernelGGL(scale, dim3(2), dim3(32), 0, 0, x, y);
}
""",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            "-fopenmp-simd",
            f"-I{include}",
            "-fsyntax-only",
            str(host),
        ],
        check=True,
        timeout=60,
    )


def test_half_helpers_follow_all_public_headers(tmp_path):
    source = tmp_path / "length.cgl"
    source.write_text(
        "shader Norm { half norm(f16vec2 v) { return length(v); } }",
        encoding="utf-8",
    )
    code = translate(str(source), backend="hip", format_output=False)
    assert (
        code.index("#endif")
        < code.index("#include <hip/hip_fp16.h>")
        < code.index("cgl_to_half(")
        < code.index("cgl_cgl_half2_length(")
    )
