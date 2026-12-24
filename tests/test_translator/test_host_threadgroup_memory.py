"""Threadgroup memory arguments of Metal kernels, whose size the host sets (#5495)."""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.test_translator.test_memory_views import (
    TARGETS,
    _assembly,
    _run,
    _vulkan_runtime,
    lowering,
)

KERNEL = """#include <metal_stdlib>
using namespace metal;
void keep(threadgroup int* cells, int value, uint at) { cells[at] = value; }
kernel void sort(device int* data [[buffer(0)]], threadgroup int* scratch [[threadgroup(0)]],
                 threadgroup short* order [[threadgroup(1)]],
                 ushort3 place [[thread_position_in_threadgroup]],
                 uint i [[thread_position_in_grid]]) {
    keep(scratch, data[i], place.x);
    order[place.x] = short(i + 5);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    data[i + 1] = scratch[place.x] * 10 + int(order[place.x]);
}
"""
DECLARED = {
    "slang": (
        r"constant_id\((\d+)\)\] const int sort_scratch_bytes = 8192;",
        r"groupshared int scratch\[\(?sort_scratch_bytes / 4\)?\]",
    ),
    "vulkan": (r"OpDecorate %\d+ SpecId (\d+)", r"OpVariable %\d+ Workgroup"),
    "wgsl": (
        r"override sort_scratch_bytes: i32 = 8192;",
        r"var<workgroup> scratch: array<i32, \(?sort_scratch_bytes / 4\)?>;",
    ),
}


@pytest.fixture(name="code")
def _code(tmp_path, request):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL, encoding="utf-8")
    return crosstl.translate(str(path), request.param, format_output=False)


@pytest.mark.parametrize(
    ("target", "code"), [(target, target) for target in TARGETS], indirect=["code"]
)
def test_the_host_sizes_the_memory(tmp_path, target, code):
    for pattern in DECLARED[target]:
        assert re.search(pattern, code), code
    ids = re.findall(DECLARED["vulkan"][0], code) if target == "vulkan" else []
    assert len(ids) == len(set(ids))
    if target == "wgsl":
        # naga writes no SPIR-V for a module with pipeline overrides, which the host fixes.
        if shutil.which("naga") is None:
            pytest.skip("naga is not installed")
        module = tmp_path / "out.wgsl"
        module.write_text(code, encoding="utf-8")
        ran = subprocess.run(["naga", str(module)], capture_output=True, text=True)
        assert ran.returncode == 0, ran.stdout + ran.stderr + code
        return
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(target)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    data = (7).to_bytes(4, "little") + bytes(4)
    (out,) = _run(tmp_path, env, _assembly(target, code), [data])
    assert int.from_bytes(out[4:], "little") == 75
