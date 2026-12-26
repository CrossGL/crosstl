"""Kernels of one file that give one name to buffers or arguments of different types.

A helper that reads a buffer through a pointer is written for each buffer it is given, by the buffer's name.
"""

import re
import shutil
import struct
import subprocess

import pytest

import crosstl
from tests.kernel_value_helpers import run_code

ARGUMENTS = """
template <typename T> __device__ void put(T* buffer, T value, int at) { buffer[at] = value; }
extern "C" __global__ void bytes(uint8_t* buffer, uint8_t value) { put(buffer, value, 1); }
extern "C" __global__ void floats(float* buffer, int factor, float value) { put(buffer, value * factor, 1); }
"""
VIEWS = """
__device__ unsigned pair(const uint8_t* bytes, int at) {
  return bytes[at] + 256u * *(const uint16_t*)(bytes + 2);
}
extern "C" __global__ void first(const uint8_t* source, uint32_t* result) { result[0] = pair(source, 1); }
extern "C" __global__ void second(uint32_t* result, const uint32_t* source) {
  result[1] = pair((const uint8_t*)source, 1);
}
"""
WORDS = [0x44332211, 0x88776655]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _translated(tmp_path, source, target):
    path = tmp_path / "kernels.cu"
    path.write_text(source)
    options = {"source_options": {"threadgroup_size": 1}}
    return crosstl.translate(str(path), backend=target, format_output=False, **options)


@pytest.mark.parametrize(
    "source, kernel, buffers, expected",
    [
        (ARGUMENTS, "bytes", [[7, 7], [200, 0, 0, 0]], [7, 200]),
        (ARGUMENTS, "floats", [[7, 7], [3, _bits(2.5), 0, 0]], [7, _bits(7.5)]),
        (VIEWS, "first", [WORDS, [0, 0]], [0x443322, 0]),
        (VIEWS, "second", [[0, 0], WORDS], [0, 0x443322]),
    ],
)
def test_each_kernel_uses_its_own_buffers(tmp_path, source, kernel, buffers, expected):
    code = _translated(tmp_path, source, "vulkan")
    entries = re.findall(r"^\s*OpEntryPoint .*\n", code, re.M)
    (chosen,) = (entry for entry in entries if f'"{kernel}"' in entry)
    code = code.replace("".join(entries), chosen)
    contents = run_code(tmp_path, None, code, [("I", b) for b in buffers], 1)
    assert expected in contents


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
@pytest.mark.parametrize("source", [ARGUMENTS, VIEWS])
def test_dxc_takes_each_kernel(tmp_path, source):
    path = tmp_path / "kernels.hlsl"
    path.write_text(_translated(tmp_path, source, "directx"))
    for entry in ("CSMain", "CSMain_2"):
        command = ["dxc", "-T", "cs_6_6", "-HV", "2021", "-enable-16bit-types"]
        command += ["-E", entry, str(path)]
        result = subprocess.run(command, capture_output=True, text=True)
        assert result.returncode == 0, result.stderr[-2000:]


@pytest.mark.parametrize("source", [ARGUMENTS, VIEWS])
@pytest.mark.parametrize("target", ["wgsl", "slang", "rust"])
def test_other_targets_take_the_kernels(tmp_path, source, target):
    assert _translated(tmp_path, source, target)
