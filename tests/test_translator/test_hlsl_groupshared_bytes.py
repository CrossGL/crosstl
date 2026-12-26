"""Threadgroup arrays of bytes in HLSL: an ``int`` per byte can take more than the 32 KiB that Direct3D allows."""

import re
import shutil
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import run_code

# PyTorch's radix sort stages 4,096 keys and as many indices, beside counters, before it scatters them.
SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void scatter(device const int* in [[buffer(0)]], device int* out [[buffer(1)]],
                    uint i [[thread_position_in_threadgroup]], uint g [[thread_position_in_grid]]) {
  threadgroup KEY keys[4096];
  threadgroup uint ids[INDICES];
  keys[1024 * i] = KEY(in[g]);
  ids[i] = g;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint next = (i + 1) % 4;
  threadgroup KEY* moved = keys + 1024;
  if (next > 0) { moved[1024 * (next - 1)] += KEY(1); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int key = keys[1024 * next];
  out[g] = key * 10 + int(max(key, 0) > 0) + int(ids[next] - ids[next]);
}
"""


def _hlsl(tmp_path, key, indices):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE.replace("KEY", key).replace("INDICES", str(indices)))
    code = crosstl.translate(str(path), backend="directx", format_output=False)
    sizes = zip("XYZ", (4, 1, 1))
    return "".join(f"#define CROSSGL_WORKGROUP_SIZE_{a} {n}\n" for a, n in sizes) + code


@pytest.mark.parametrize(
    "key, stored, expected",
    [
        ("char", "int16_t", [-1270, -40, 81, 1001]),
        ("uchar", "uint16_t", [1291, 2521, 81, 1001]),
    ],
)
def test_bytes_take_16_bits_in_a_kernel_over_the_limit(tmp_path, key, stored, expected):
    code = _hlsl(tmp_path, key, 4100)
    assert re.search(rf"groupshared {stored} \w*keys\w*\[4096\];", code), code
    assert re.search(r"groupshared uint \w*ids\w*\[4100\];", code), code
    buffers = [("i", [100, 128, -5, 7]), ("i", [0, 0, 0, 0])]
    _in, written = run_code(tmp_path, "hlsl", code, buffers, 1)
    assert written == expected


def test_dxc_accepts_the_kernel_over_the_limit(tmp_path):
    dxc = shutil.which("dxc")
    if dxc is None:
        pytest.skip("dxc is not installed")
    path = tmp_path / "k.hlsl"
    path.write_text(_hlsl(tmp_path, "char", 4100))
    command = [dxc, "-T", "cs_6_2", "-enable-16bit-types", "-E", "CSMain", str(path)]
    run = subprocess.run(
        [*command, "-Fo", str(tmp_path / "k.dxil")], capture_output=True, text=True
    )
    assert run.returncode == 0, run.stderr


def test_a_kernel_within_the_limit_keeps_words(tmp_path):
    code = _hlsl(tmp_path, "char", 4096)
    assert re.search(r"groupshared int \w*keys\w*\[4096\];", code), code
