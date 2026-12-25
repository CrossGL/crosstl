"""``std::numeric_limits`` in CUDA and HIP sources."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl
from crosstl.backend.CUDA import numeric_limits
from tools.coverage import validators

KERNEL = """#include <cuda/std/limits>
typedef long long wide;
template <typename T> __device__ T lowest_of() { return ::cuda::std::numeric_limits<T>::lowest(); }
template <typename T> __device__ T largest(const T* from, int count) {
  T best = lowest_of<T>();
  for (int i = 0; i < count; ++i) best = from[i] > best ? from[i] : best;
  return best;
}
extern "C" __global__ void k(int* o, float* f, const int* a, const float* b, int count) {
  o[0] = largest(a, count);
  f[0] = largest(b, count);
  o[1] = std::numeric_limits<unsigned int>::digits;
  o[2] = std::numeric_limits<wide>::max() > 5 ? 1 : 0;
  f[1] = std::numeric_limits<float>::infinity();
}
"""


@pytest.mark.parametrize(
    "target", ["cuda", "hip", "mojo", "rust", "metal", "slang", "opengl"]
)
def test_limits_are_values(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(KERNEL, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "numeric_limits" not in code
    assert "lowest_of_int" in code and "lowest_of_float" in code
    assert "2147483647" in code and "3.402823" in code
    name = {"opengl": "glsl"}.get(target, target)
    if validators.available(name):
        verdict = validators.validate(name, code, "compute")
        assert verdict.accepted, verdict.log


def test_limits_reach_opencl(tmp_path):
    source = """extern "C" __global__ void k(int* o, float* f, int n) {
  o[0] = n > 0 ? std::numeric_limits<int>::lowest() : std::numeric_limits<int>::digits;
  f[0] = std::numeric_limits<float>::max();
}
"""
    path = tmp_path / "kernel.cu"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "numeric_limits" not in code
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log


@pytest.mark.skipif(shutil.which("g++") is None, reason="needs g++")
def test_values_are_those_of_the_standard_library(tmp_path):
    members = "max min lowest epsilon round_error infinity denorm_min".split()
    constants = "digits digits10 max_digits10 min_exponent max_exponent radix is_signed is_integer is_exact has_infinity".split()  # fmt: skip
    types = [
        "signed char", "short", "int", "int64_t", "unsigned char", "unsigned short", "unsigned int", "uint64_t",
        "float", "double",
    ]  # fmt: skip
    checks = [
        f'  if (!({numeric_limits._expression(name, member)} == std::numeric_limits<{name}>::{member}{call})) puts("{name} {member}");'
        for name in types
        for names, call in ((members, "()"), (constants, ""))
        for member in names
    ]
    source = tmp_path / "check.cpp"
    source.write_text(
        "#include <cmath>\n#include <cstdint>\n#include <cstdio>\n#include <limits>\nint main() {\n"
        + "\n".join(checks)
        + "\n}\n",
        encoding="utf-8",
    )
    program = tmp_path / "check"
    subprocess.run(["g++", "-o", str(program), str(source)], check=True)
    done = subprocess.run([str(program)], capture_output=True, text=True, check=True)
    assert done.stdout == ""
