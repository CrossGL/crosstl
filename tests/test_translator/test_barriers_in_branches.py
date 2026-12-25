"""A barrier in a branch that some invocations take is reached by all of them in targets that need it."""

import re

import pytest

import crosstl
from tools.coverage import validators

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float* o [[buffer(0)]], threadgroup float* m [[threadgroup(0)]],
              constant int& n [[buffer(1)]], uint l [[thread_index_in_threadgroup]]) {
  float s = l;
  if (CONDITION) {
    const int at = l / 2;
    m[at] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s += m[at ^ 1];
  } ELSE
  o[l] = s;
}
"""


def _translate(tmp_path, target, condition, otherwise=""):
    path = tmp_path / "k.metal"
    path.write_text(KERNEL.replace("CONDITION", condition).replace("ELSE", otherwise))
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "wgsl" and validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log
    return re.sub(r"\s+", " ", code)


def test_the_branch_closes_before_the_barrier(tmp_path):
    code = _translate(tmp_path, "wgsl", "(l & 1) == 0", "else { s = 5; }")
    assert re.search(
        r"var taken: bool = \(\(l & 1\) == 0\); var at: i32 = 0; if \(taken\) \{ at = [^;]*; m\[at\] = s; \} "
        r"else \{ s = [^;]*; \} workgroupBarrier\(\); if \(taken\) \{ s \+= m\[\(at \^ 1\)\]; \}",
        code,
    ), code


def test_a_condition_the_workgroup_shares_keeps_the_branch(tmp_path):
    code = _translate(tmp_path, "wgsl", "n > 2")
    assert "taken" not in code


@pytest.mark.parametrize(
    "target", ["vulkan", "slang", "directx", "opengl", "cuda", "mojo"]
)
def test_the_other_targets_close_it_too(tmp_path, target):
    code = _translate(tmp_path, target, "(l & 1) == 0")
    assert "taken" in code


def test_metal_keeps_the_branch(tmp_path):
    assert "taken" not in _translate(tmp_path, "metal", "(l & 1) == 0")


def test_an_early_return_in_a_kernel_with_subgroup_operations_reaches_the_barrier(
    tmp_path,
):
    path = tmp_path / "k.metal"
    path.write_text("""#include <metal_stdlib>
using namespace metal;
static void run(device float* o, threadgroup float* m, int n, uint l, uint lane) {
  float s = l;
  if (int(l) >= n) return;
  s += simd_shuffle_down(s, 1);
  if (lane == 0) { m[l] = s; threadgroup_barrier(mem_flags::mem_threadgroup); s = m[l]; }
  o[l] = s;
}
kernel void k(device float* o [[buffer(0)]], threadgroup float* m [[threadgroup(0)]],
              constant int& n [[buffer(1)]], uint l [[thread_index_in_threadgroup]],
              uint lane [[thread_index_in_simdgroup]]) { run(o, m, n, l, lane); }
""")
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    flat = re.sub(r"\s+", " ", code)
    assert "} } workgroupBarrier(); if (still_running) { if (taken) {" in flat, code
    if validators.command("naga"):
        result = validators.validate("wgsl", code, "compute")
        assert result.accepted, result.log
