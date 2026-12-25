"""Arrays sized by constant locals, whose values SPIR-V, WGSL and Slang need at compile time."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
constant short GROUPS = 2;
template<short W>
kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  constexpr short PADDED = (W + 7) & ~(8 - 1);
  constexpr short HALF = PADDED / 8;
  constexpr short N = HALF / GROUPS;
  float lo[N];
  for (short n = 0; n < N; ++n) lo[n] = n;
  if (i > 3) {
    constexpr int N = 5 + int(GROUPS);
    float hi[N];
    hi[i % N] = 1;
    o[i] = hi[0];
  }
  o[i] = lo[i % N] + HALF;
}
typedef decltype(k<32>) k_t;
template [[host_name("k32")]] kernel k_t k<32>;
template [[host_name("k64")]] kernel k_t k<64>;
"""
CHECKS = {
    "vulkan": ("spirv-as in.out -o out.spv", "spirv-val out.spv"),
    "wgsl": ("naga in.wgsl",),
    "slang": ("slangc in.slang -target spirv -o out.spv",),
}


@pytest.mark.parametrize("target", sorted(CHECKS))
def test_constant_locals_size_arrays(tmp_path, target):
    path = tmp_path / "in.metal"
    path.write_text(SOURCE, encoding="utf-8")
    code = crosstl.translate(str(path), target, format_output=False)
    suffix = {"vulkan": "out"}.get(target, target)
    (tmp_path / f"in.{suffix}").write_text(code, encoding="utf-8")
    if target != "vulkan":
        for size in (2, 4, 7):
            assert re.search(rf"(array<f32, |(lo|hi)\[){size}[>\]]", code)
    for command in CHECKS[target]:
        if shutil.which(command.split()[0]) is None:
            pytest.skip(f"{command.split()[0]} is not installed")
        result = subprocess.run(
            command.split(), cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr


def test_a_run_time_local_does_not_size_an_array(tmp_path):
    path = tmp_path / "in.cgl"
    path.write_text(
        """shader M { compute { buffer float* o; void main() {
            const uint n = gl_GlobalInvocationID.x;
            float a[n];
            o[0] = a[0];
        } } }""",
        encoding="utf-8",
    )
    with pytest.raises(Exception, match="extent"):
        crosstl.translate(str(path), "vulkan", format_output=False)


@pytest.mark.parametrize("target", ["wgsl", "opengl", "directx"])
def test_a_constant_picks_between_run_time_values(tmp_path, target):
    path = tmp_path / "in.cgl"
    path.write_text(
        """shader M { compute { buffer int* o; void main() {
            int x = int(gl_GlobalInvocationID.x);
            const int y = true ? x + 1 : 2;
            const int N = 3;
            int a[N];
            a[0] = y;
            o[x] = a[0];
        } } }""",
        encoding="utf-8",
    )
    assert "3" in crosstl.translate(str(path), target, format_output=False)
