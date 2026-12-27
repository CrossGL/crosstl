"""OpenCL C's asynchronous copies between global and local memory (OpenCL C 3.0 section 6.15.11).

Every program with one was refused but for one shape, and that one copied at most one element per work-item and did
not wait for the copy.
"""

from __future__ import annotations

import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
}
# Four work-items copy 13 elements and a strided run of 6, then write every third element of the output.
KERNEL = """
__kernel __attribute__((reqd_work_group_size(4, 1, 1)))
void run(__global const int* in, __global int* out) {
  __local int all[13], some[6];
  event_t events[2];
  events[0] = async_work_group_copy(all, in + 2, 13, 0);
  events[1] = async_work_group_strided_copy(some, &in[1], 6, 4, events[0]);
  wait_group_events(2, events);
  size_t id = get_local_id(0);
  for (size_t i = id; i < 13; i += 4) all[i] *= 10;
  barrier(CLK_LOCAL_MEM_FENCE);
  event_t last = async_work_group_copy(out + 20, all, 13, 0);
  if (id < 4) last = async_work_group_strided_copy(out, (const __local int*)some, 6, 3, last);
  wait_group_events(1, &last);
}
"""


def _write(tmp_path, code):
    path = tmp_path / "copies.cl"
    path.write_text(code, encoding="utf-8")
    return path


@pytest.mark.parametrize("target", TARGETS)
def test_copies_move_every_element_once(tmp_path, target):
    code = crosstl.translate(str(_write(tmp_path, KERNEL)), target, format_output=False)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(TARGETS[target])
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(TARGETS[target], code)
    assert assembly, code
    values = [100 + n for n in range(32)]
    buffers = [struct.pack("<32i", *values), bytes(128)]
    _, out = _run(tmp_path, env, assembly, buffers)
    out = struct.unpack("<32i", out)
    assert out[:18:3] == tuple(values[1:25:4])
    assert not any(out[n] for n in range(20) if n % 3)
    assert out[20:] == tuple(10 * value for value in values[2:14])


def test_the_index_avoids_the_names_of_the_program(tmp_path):
    code = """
    __kernel void run(__global const int* cgl_k, __local int* l, __global int* out) {
      event_t e = async_work_group_copy(l, cgl_k, 8, 0);
      wait_group_events(1, &e);
      out[get_global_id(0)] = l[get_local_id(0)];
    }
    """
    text = crosstl.translate(str(_write(tmp_path, code)), "cgl", format_output=False)
    assert "l[cgl_k_] = cgl_k[cgl_k_];" in text
    assert "event" not in text


@pytest.mark.parametrize(
    "copy",
    (
        "async_work_group_copy(l, in, n++, 0);",
        "async_work_group_strided_copy(pick(l), in, 8, 2, 0);",
        "event_t e = n ? async_work_group_copy(l, in, 8, 0) : 0;",
    ),
    ids=("side-effect", "unknown-address-space", "conditional"),
)
def test_copies_that_have_no_loop_are_refused(tmp_path, copy):
    code = f"""
    __local int* pick(__local int* p) {{ return p; }}
    __kernel void run(__global const int* in, __local int* l, int n) {{ {copy} }}
    """
    with pytest.raises(Exception, match="async_work_group"):
        crosstl.translate(str(_write(tmp_path, code)), "metal", format_output=False)


def test_a_program_may_define_the_names_itself(tmp_path):
    code = """
    void wait_group_events(int n, __global int* p) { p[0] = n; }
    __kernel void run(__global int* out) { wait_group_events(3, out); }
    """
    text = crosstl.translate(str(_write(tmp_path, code)), "cgl", format_output=False)
    assert "barrier" not in text.lower()
