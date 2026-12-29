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


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize(
    "body",
    [
        "d[0] = int((size_t)s); { int s = 2; d[2] = s; }",
        "{ int s = 2; d[2] = s; } d[0] = int((size_t)(s + 1));",
        "d[0] = int((size_t)own); { int own = 2; d[2] = own; }",
    ],
)
def test_an_inner_value_does_not_hide_an_outer_address(tmp_path, target, body):
    path = tmp_path / "go.cu"
    path.write_text(f"""
extern "C" __global__ void go(const float* s, int* d) {{
  float own[2] = {{s[0], s[1]}}; {body} d[1] = int(own[1]);
}}
""")
    with pytest.raises(PointerReinterpretationError, match="address of a pointer"):
        crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
def test_a_shadowing_integer_still_converts_to_a_number(tmp_path, target):
    source = """
extern "C" __global__ void go(const float* s, int* d) {
  d[1] = int(s[0]);
  { int s = 2; d[0] = int((size_t)s); }
  d[2] = int(s[1]);
}
"""
    buffers = [("f", [5.0, 7.0]), ("i", [0] * 3)]
    _read, written = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cu")
    assert [*written] == [2, 5, 7]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_an_array_member_keeps_its_address_when_another_record_has_a_scalar(
    tmp_path, target
):
    path = tmp_path / "go.cu"
    path.write_text("""
struct Packet { int x[2]; };
struct Control { int x; };
extern "C" __global__ void go(int* d) {
  Packet p; p.x[0] = 5;
  Control c; c.x = 7;
  d[0] = int((size_t)p.x); d[1] = p.x[0]; d[2] = c.x;
}
""")
    with pytest.raises(PointerReinterpretationError, match="address of a pointer"):
        crosstl.translate(str(path), target, format_output=False)


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan"])
def test_an_array_member_does_not_turn_a_swizzle_into_an_address(tmp_path, target):
    source = """
struct Packet { int x[2]; };
extern "C" __global__ void go(int* d) {
  Packet p; p.x[0] = 5;
  d[0] = int((size_t)make_int2(d[1], 3).x); d[2] = int((size_t)p.x[0]);
}
"""
    (written,) = kernel_values(
        tmp_path, source, target, [("i", [0, 7, 0])], 1, suffix=".cu"
    )
    assert [*written] == [7, 7, 5]
