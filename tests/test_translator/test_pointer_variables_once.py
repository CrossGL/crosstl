"""Programs whose pointers no HLSL, GLSL or SPIR-V generator writes itself get their final form at the first try."""

import struct

import pytest

import crosstl
from crosstl import _crosstl as translator
from tests.kernel_value_helpers import kernel_values, run_code

ROWS = """
#include <metal_stdlib>
using namespace metal;

kernel void row_sums(
    device const float3* points [[buffer(0)]],
    device float* sums [[buffer(1)]],
    constant uint& length [[buffer(2)]],
    uint row [[thread_position_in_grid]]) {
  device const float3* first = points + row * length;
  float3 total = float3(0.0f);
  for (uint i = 0; i < length; ++i) {
    total += first[i];
  }
  sums[row] = total.x + 10.0f * total.y + 100.0f * total.z;
}
"""
CHOICE = """
#include <metal_stdlib>
using namespace metal;

inline uint third(device const uint* some, device const uint* others, uint state) {
  device const uint* chosen = (state == 2u) ? some : others;
  return chosen[state] + as_type<uint>(as_type<float>(chosen[2]));
}

kernel void pick(
    device const uint* some [[buffer(0)]],
    device const uint* others [[buffer(1)]],
    device uint* result [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  result[i] = third(some, others, i + 1u);
}
"""
SHARED = """
#include <metal_stdlib>
using namespace metal;
struct Range { uint first; uint last[2]; };

inline void measure(threadgroup uint* total, threadgroup atomic_uint* seen, threadgroup Range* range, uint n) {
  *total = n + 7u;
  atomic_fetch_add_explicit(seen, n, memory_order_relaxed);
  range->first = n;
  range->last[1] = 2u * n;
}

kernel void count(device uint* result [[buffer(0)]], constant uint& n [[buffer(1)]]) {
  threadgroup uint total;
  threadgroup atomic_uint seen;
  threadgroup Range range;
  atomic_store_explicit(&seen, 1u, memory_order_relaxed);
  measure(&total, &seen, &range, n);
  result[0] = total;
  result[1] = atomic_load_explicit(&seen, memory_order_relaxed);
  result[2] = range.first + range.last[1];
}
"""
# Tensors as ggml passes them: bytes, and rows of floats at a byte offset.
BYTES = """
#include <metal_stdlib>
using namespace metal;

kernel void twice(
    device char* dst [[buffer(0)]],
    device const char* src [[buffer(1)]],
    constant uint& stride [[buffer(2)]],
    uint i [[thread_position_in_grid]]) {
  device const float4* from = (device const float4*)(src + i * stride);
  device float* to = (device float*)((device char*)dst + i * stride);
  to[0] = from->x * 2.0f;
  ((device float4*)(dst + i * stride))->yz = from->yz;
  *((device uint*)(dst + i * stride) + 3) = 7u + i;
}
"""
PLAIN = """
kernel void copy(device char* to [[buffer(0)]], device const char* from [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  to[i] = from[i];
}
"""


@pytest.fixture
def imports(monkeypatch):
    """The ``word_views`` argument of each import of a program."""
    asked, original = [], translator._target_program

    def counted(*arguments, **options):
        asked.append(options.get("word_views", False))
        return original(*arguments, **options)

    monkeypatch.setattr(translator, "_target_program", counted)
    return asked


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_a_pointer_into_padded_vectors(tmp_path, imports, target):
    points = [float(n % 4 != 3) * (n + 1) for n in range(24)]
    buffers = [("f", points), ("f", [0.0, 0.0]), ("I", [3])]
    values = kernel_values(tmp_path, ROWS, target, buffers, 2)
    expected = []
    for row in range(2):
        x, y, z = (
            sum(points[12 * row + 4 * i + lane] for i in range(3)) for lane in range(3)
        )
        expected.append(x + 10 * y + 100 * z)
    assert list(values[1]) == expected
    assert not any(imports)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_a_pointer_to_one_of_two_buffers(tmp_path, imports, target):
    some, others = [5, 6, 7, 8], [50, 60, 70, 80]
    buffers = [("I", some), ("I", others), ("I", [0, 0, 0])]
    values = kernel_values(tmp_path, CHOICE, target, buffers, 3)
    assert list(values[2]) == [130, 14, 150]
    assert not any(imports)


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_the_address_of_a_threadgroup_number(tmp_path, imports, target):
    buffers = [("I", [0, 0, 0]), ("I", [5])]
    values = kernel_values(tmp_path, SHARED, target, buffers, 1)
    assert list(values[0]) == [12, 6, 15]
    assert not any(imports)


@pytest.mark.parametrize("target", ["directx", "opengl"])
def test_floats_in_a_buffer_of_bytes(tmp_path, imports, target):
    rows = struct.pack("<8f", 1.5, 2.5, 3.5, 4.5, 5.5, 6.5, 7.5, 8.5)
    buffers = [("b", [0] * 32), ("b", list(struct.unpack("32b", rows))), ("I", [16])]
    values = kernel_values(tmp_path, BYTES, target, buffers, 2)
    written = struct.pack("<3fI3fI", 3.0, 2.5, 3.5, 7, 11.0, 6.5, 7.5, 8)
    assert struct.pack("32b", *values[0]) == written
    assert not any(imports)


def test_a_kernel_without_the_address_keeps_its_buffers(tmp_path, imports):
    """A GLSL file holds one kernel, so only the kernel that needs it gets the second form."""
    path = tmp_path / "kernels.metal"
    path.write_text(SHARED + PLAIN, encoding="utf-8")
    artifacts = crosstl.translate_artifacts(str(path), "opengl", format_output=False)
    path.write_text(SHARED.split("struct")[0] + PLAIN, encoding="utf-8")
    alone = crosstl.translate_artifacts(str(path), "opengl", format_output=False)
    codes = [artifact.code for artifact in artifacts]
    assert len(codes) == 2 and alone[0].code in codes
    assert imports.count(True) == 1


# A loader like the private records in Candle's scaled dot product attention
# kernels. Its two members point into different address spaces.
LOADER = """
#include <metal_stdlib>
using namespace metal;

struct Loader { threadgroup uint* destination; device const uint* source; };

kernel void load_tile(device const uint* src [[buffer(0)]], device uint* out [[buffer(1)]]) {
  threadgroup uint tile[2];
  Loader loader;
  loader.destination = tile;
  loader.source = src;
  loader.destination[0] = loader.source[1];
  out[0] = tile[0] + 33u;
}
"""
OTHER = """
kernel void other(device const uint* src [[buffer(0)]], device uint* out [[buffer(1)]]) {
  out[0] = src[0] + 14u;
}
"""


def test_a_spirv_library_splits_private_pointer_members_on_the_first_import(
    tmp_path, imports, monkeypatch
):
    path = tmp_path / "loaders.metal"
    path.write_text(LOADER + OTHER, encoding="utf-8")
    code = crosstl.translate(str(path), "vulkan", format_output=False)
    assert imports == [False]
    assert code.count("OpEntryPoint GLCompute") == 2

    # Forcing the generator to try its own form first must give the same
    # program after its pointer refusal and a second import.
    monkeypatch.setattr(translator, "refused_pointer_members", lambda *_: False)
    imports.clear()
    assert crosstl.translate(str(path), "vulkan", format_output=False) == code
    assert imports == [False, True]
    buffers = [("I", [91, 17]), ("I", [0, 23])]
    assert run_code(tmp_path, None, code, buffers, 1) == [[91, 17], [50, 23]]


def test_selecting_one_spirv_loader_keeps_its_single_kernel_form(tmp_path, imports):
    path = tmp_path / "loaders.metal"
    path.write_text(LOADER + OTHER, encoding="utf-8")
    selected = crosstl.translate(
        str(path), "vulkan", format_output=False, entry_point="load_tile"
    )
    path.write_text(LOADER, encoding="utf-8")
    assert crosstl.translate(str(path), "vulkan", format_output=False) == selected
    assert selected.count("OpEntryPoint GLCompute") == 1
    assert imports == [False, False]
