"""Addresses of the buffers that a kernel takes: their low bits are known, and nothing else is."""

import pytest

import crosstl
from crosstl.translator.codegen.pointer_reinterpret import PointerReinterpretationError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

CUDA = """
__device__ int low(const float* p) { return (int)((size_t)p & 15); }
extern "C" __global__ void go(const float* s, int* d) {
  d[0] = int((size_t)(s + 1) & 7);
  d[1] = reinterpret_cast<unsigned long>(d) % 16 == 0 ? 10 : 20;
  d[2] = low(s + int(s[0]));
}
"""
METAL = """
#include <metal_stdlib>
using namespace metal;
inline int low(const device float* p) { return int(reinterpret_cast<ulong>(p) & 15); }
kernel void go(const device float* s [[buffer(0)]], device int* d [[buffer(1)]]) {
  d[0] = int((ulong)(s + 1) & 7);
  d[1] = reinterpret_cast<ulong>(d) % 16 == 0 ? 10 : 20;
  d[2] = low(s + int(s[0]));
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".metal"])
def test_low_bits(tmp_path, suffix, target):
    source = CUDA if suffix == ".cu" else METAL
    buffers = [("f", [3.0, 0.0]), ("i", [0] * 3)]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)
    assert [*written] == [4, 10, 12]


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "address",
    ["(size_t)s", "(size_t)(s + 1)", "reinterpret_cast<size_t>(s) >> 4", "(size_t)own"],
)
def test_a_whole_address_is_refused(tmp_path, address, target):
    path = tmp_path / "go.cu"
    path.write_text(f"""
extern "C" __global__ void go(const float* s, int* d) {{
  float own[2] = {{s[0], s[1]}}; d[0] = int({address}); d[1] = int(own[1]);
}}
""")
    with pytest.raises(PointerReinterpretationError, match="address of a pointer"):
        crosstl.translate(str(path), target, format_output=False)
