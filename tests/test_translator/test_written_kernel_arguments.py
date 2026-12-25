"""Kernels of CUDA, HIP and OpenCL C that change the arguments the host passed them by value."""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, run_code

CUDA = """
{include}
__global__ void k(float* o, int n, float s) {{
  int i = 0;
  do {{
    o[i++] = s;
    s *= 2;
  }} while (--n > 0);
}}
"""

SOURCES = {
    ".cu": CUDA.format(include=""),
    ".hip": CUDA.format(include="#include <hip/hip_runtime.h>"),
    ".cl": (
        """
void halve(float* value) { *value *= 0.5f; }
__kernel void k(__global float* o, int n, float s) {
  int i = 0;
  s *= 4;
  halve(&s);
  halve(&s);
  do {
    o[i++] = s;
    s *= 2;
  } while (--n > 0);
}
"""
    ),
}


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
@pytest.mark.parametrize("suffix", sorted(SOURCES))
def test_a_kernel_changes_its_own_copy_of_an_argument(tmp_path, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCES[suffix])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    three, start = 3, struct.unpack("<i", struct.pack("<f", 1.5))[0]
    if suffix == ".hip" and target != "directx":
        # HIP's importer binds each argument on its own.
        arguments = [("i", [three, 0, 0, 0]), ("i", [start, 0, 0, 0])]
    elif suffix == ".cu" and target == "opengl":
        # OpenGL numbers uniform blocks apart from buffers. The numbers for Vulkan put ``n`` last.
        arguments = [("i", [start, 0, 0, 0]), ("i", [three, 0, 0, 0])]
    else:
        arguments = [("i", [three, start, 0, 0])]
    buffers = [("f", [0.0] * 4), *arguments]
    after = run_code(tmp_path, VALUE_TARGETS[target], code, buffers, 1)
    assert after == [[1.5, 3.0, 6.0, 0.0], *(values for _kind, values in arguments)]


@pytest.mark.parametrize("target", ["metal", "opencl"])
@pytest.mark.parametrize("suffix", sorted(SOURCES))
def test_nothing_writes_the_arguments_of_the_host(tmp_path, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(SOURCES[suffix])
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert re.search(r"\bs_copy \*=", code) and "--n_copy" in code
    assert not re.search(r"\bs \*=|--n\b", code)
