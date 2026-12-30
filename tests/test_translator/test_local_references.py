"""A local reference is another name for the object it was bound to, on every target.

Metal's ``thread float& r = values[i];`` became a variable of its own in SPIR-V and WGSL output, and so did references
to workgroup memory in HLSL and GLSL output, so writes through them were lost.
"""

from __future__ import annotations

import re
import shutil
import struct

import pytest

import crosstl
from crosstl.translator.semantics.local_references import (
    LocalReferenceUnsupportedError,
)
from tests.test_translator.test_memory_views import _run, _vulkan_runtime
from tools.coverage import execution, lowering

TARGETS = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "vulkan",
    "wgsl": "wgsl",
    "slang": "slang",
}
KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Item {{ float weight; float4 sides; uint counts[2]; }};
inline void grow(thread float& x) {{ x += 5.0f; }}
inline void grow_shared(threadgroup float& x) {{ x += 5.0f; }}
inline void grow_item(device Item& x) {{ x.weight += 5.0f; }}
kernel void run(device const float* src [[buffer(0)]], device float* dst [[buffer(1)]],
                device Item* items [[buffer(2)]], uint i [[thread_position_in_grid]]) {{
  float a[4] = {{src[0], src[1], src[2], src[3]}};
  threadgroup float t[4];
  for (uint k = 0; k < 4; ++k) t[k] = src[k];
  uint j = i + 1;
  {body}
}}
"""
# The statements after ``a = t = {1, 2, 3, 4}; j = 1;`` and the first elements of ``dst`` (at first ``{-1, -2, -3}``).
CASES = {
    "element": (
        "thread float& r = a[j]; r += 10; dst[0] = a[1]; dst[1] = r;",
        [12, 12],
    ),
    "index changes later": (
        "thread float& r = a[j]; j++; r = 9; dst[0] = a[1]; dst[1] = a[2];",
        [9, 3],
    ),
    "index changes through a reference": (
        "thread float& r = a[j]; thread uint& n = j; thread uint& m = n; m += 1; r = 9; dst[0] = a[1]; dst[1] = a[2];",
        [9, 3],
    ),
    "index with an effect": (
        "thread float& r = a[j++]; r = 9; r += 1; dst[0] = a[1]; dst[1] = float(j);",
        [10, 2],
    ),
    "read after a write to the object": (
        "const thread float& r = a[j]; a[1] = 7; dst[0] = r;",
        [7],
    ),
    "reference to a reference": (
        "thread float& r = a[j]; thread float& q = r; q += 1; dst[0] = a[1]; dst[1] = r;",
        [3, 3],
    ),
    "deduced type": ("thread auto& r = a[j]; r += 1; dst[0] = a[1];", [3]),
    "deduced type of a vector": (
        "uint2 pair = uint2(j, 2); thread auto& p = pair; p[1] += 1; Item s; s.counts[1] = 4;"
        " thread auto& n = s.counts; dst[0] = a[p[0]] + float(p[1]); dst[1] = float(n[j]);",
        [5, 4],
    ),
    "in a loop": (
        "for (uint k = 0; k < 4; ++k) { thread float& r = a[k]; r += float(k); } dst[0] = a[3];",
        [7],
    ),
    "argument": ("thread float& r = a[j]; grow(r); dst[0] = a[1]; dst[1] = r;", [7, 7]),
    "member and vector": (
        "Item s; s.sides = float4(1); s.counts[1] = 2; thread float4& v = s.sides; v.yz = v.zy + 3;"
        " thread uint& n = s.counts[j]; n += 3; dst[0] = s.sides.y; dst[1] = float(s.counts[1]);",
        [4, 5],
    ),
    "a hidden name": (
        "thread float& r = a[j]; { float a = 100; r += a; } dst[0] = a[1];",
        [102],
    ),
    "a temporary object": ("const float& r = a[1] * 3; a[1] = 0; dst[0] = r;", [6]),
    "workgroup memory": (
        "threadgroup float& r = t[j]; grow_shared(r); r += 1; dst[0] = t[1]; dst[1] = r;",
        [8, 8],
    ),
    "buffer": ("device float& r = dst[i]; i++; r = 4.0f; r *= 2; dst[1] = r;", [8, 8]),
    "buffer structure": (
        "device Item& r = items[j]; r.weight = 2.0f; grow_item(r); r.counts[1] = 7;"
        " dst[0] = items[1].weight; dst[1] = float(items[1].counts[1]);",
        [7, 7],
    ),
    "chosen object": (
        "thread float& r = j++ > 1 ? a[0] : a[1]; r = 3; r += j; dst[0] = a[1]; dst[1] = a[0]; dst[2] = r;",
        [5, 1, 5],
    ),
    "choice that a write changes": (
        "float x = 3; float y = 4; thread float& r = x > 0 ? x : y; r = 0; r = 8; dst[0] = x; dst[1] = y;",
        [8, 4],
    ),
}


def _translate(tmp_path, body, target):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL.format(body=body))
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_a_reference_names_its_object(tmp_path, target, case):
    body, expected = CASES[case]
    code = _translate(tmp_path, body, target)

    language = TARGETS[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly, code
    buffers = [
        struct.pack("<4f", 1, 2, 3, 4),
        struct.pack("<3f", -1, -2, -3),
        bytes(96),
    ]
    _src, dst, _items = _run(tmp_path, env, assembly, buffers)
    assert list(struct.unpack("<3f", dst))[: len(expected)] == expected


@pytest.mark.parametrize("target", ("cuda", "hip"))
def test_cuda_and_hip_write_through_the_reference(tmp_path, target):
    code = _translate(tmp_path, CASES["index changes later"][0], target)
    assert "r_index = j;" in code
    assert "a[r_index] = 9;" in code
    assert "float&" not in code.split("run(")[1]


@pytest.mark.parametrize("target", TARGETS)
def test_a_choice_is_made_once(tmp_path, target):
    if target == "vulkan":
        pytest.skip("the assembly has no names to look for")
    code = _translate(tmp_path, CASES["choice that a write changes"][0], target)
    assert len(re.findall(r"\bx > ", code)) == 1


def test_metal_keeps_its_references(tmp_path):
    code = _translate(tmp_path, CASES["element"][0], "metal")
    assert "thread float& r = a[j];" in code


@pytest.mark.parametrize("target", ("vulkan", "wgsl", "slang", "cuda"))
def test_a_reference_through_a_selected_address_is_refused(tmp_path, target):
    body = "thread float& r = *(j > 1 ? &a[0] : &a[1]); r = 3; dst[0] = a[1];"
    with pytest.raises(LocalReferenceUnsupportedError, match="'r'"):
        _translate(tmp_path, body, target)


CUDA = """struct Item { float weight; int count; float sides[2]; };
typedef float& Alias;
__global__ void run(float* data, Item* items, int k) {
  int i = blockIdx.x;
  float& moved = data[i + 1];
  i++;
  moved += 5.0f;
  Item& item = items[0];
  item.weight = moved * 2;
  Item&& cast = static_cast<Item&&>(item);
  cast.count++;
  float local[3] = {1, 2, 3};
  auto& element = local[1];
  element = item.weight;
  const float& temporary = moved * 3;
  moved = 0;
  Alias side = item.sides[1];
  side = temporary;
  float&& extended = moved + 1;
  extended += 2;
  data[0] = local[1];
  data[2] = extended;
}
"""


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", (".cu", ".hip"))
def test_cuda_and_hip_sources_keep_their_references(tmp_path, target, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(CUDA)
    code = crosstl.translate(str(path), backend=target, format_output=False)

    language = TARGETS[target]
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(language)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(language, code)
    assert assembly, code
    buffers = [struct.pack("<3f", 1, 2, 3), struct.pack("<fi2f", 0, 6, 0, 0), bytes(16)]
    data, items, *_ = _run(tmp_path, env, assembly, buffers)
    assert struct.unpack("<3f", data) == (14, 0, 3)
    assert struct.unpack("<fi2f", items) == (14, 7, 0, 21)
