"""Metal helpers that index a pointer to one value, ``x[i]`` where the call passes ``&mean``."""

from __future__ import annotations

import shutil
import subprocess

import pytest

import crosstl

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct Pair { float a; float b; };
template <int N = 1>
inline void tsum(thread float* x, threadgroup float* xs, uint lid) {
  for (int i = 0; i < N; i++) { xs[N * lid + i] = x[i]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < N; i++) { x[i] = xs[i] + x[i]; }
}
inline void twice(thread float* x, threadgroup float* xs, uint lid) { tsum(x, xs, lid); tsum(x, xs, lid); }
kernel void k(device float* o [[buffer(0)]], uint lid [[thread_index_in_threadgroup]]) {
  threadgroup float local_buffer[32];
  float mean = o[lid];
  tsum(&mean, local_buffer, lid);
  Pair pair = {mean, 1.0f};
  twice(&pair.b, local_buffer, lid);
  o[lid] = pair.a + pair.b;
}
"""
STEPPED = """#include <metal_stdlib>
using namespace metal;
void add(thread float* x, thread int& i) { x[i++] += 1.0f; }
kernel void k(device float* o [[buffer(0)]]) {
  float mean = o[0]; int i = 0;
  add(&mean, i);
  o[0] = mean + i;
}
"""
COMMANDS = {
    "vulkan": "spirv-as out -o out.spv && spirv-val out.spv",
    "slang": "mv out out.slang && slangc out.slang -target spirv -o out.spv",
    "wgsl": "mv out out.wgsl && naga out.wgsl",
}
TOOLS = {"vulkan": "spirv-val", "slang": "slangc", "wgsl": "naga"}


def _translate(tmp_path, source, target):
    path = tmp_path / "in.metal"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", COMMANDS)
def test_the_only_object_is_read_and_written(tmp_path, target):
    code = _translate(tmp_path, SOURCE, target)
    if target == "wgsl":
        assert "local_buffer[i] + (*x)" in code
    if shutil.which(TOOLS[target]):
        (tmp_path / "out").write_text(code, encoding="utf-8")
        result = subprocess.run(
            ["sh", "-c", COMMANDS[target]], cwd=tmp_path, capture_output=True, text=True
        )
        assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("target", ["slang", "wgsl"])
def test_an_index_with_a_side_effect_is_refused(tmp_path, target):
    with pytest.raises(ValueError):
        _translate(tmp_path, STEPPED, target)
