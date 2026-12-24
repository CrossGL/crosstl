"""An array member of a structure loaded from a buffer keeps its element type in SPIR-V.

``items[1].m[1]`` was read with an element type guessed from the array's type name: ``int`` for ``uint`` elements,
which spirv-val rejects, and ``float`` for vectors and structures, which refused the program.
"""

from __future__ import annotations

import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _run, _vulkan_runtime

KERNEL = """#include <metal_stdlib>
using namespace metal;
struct In {{ uint a; float b[2]; }};
struct Item {{ float weight; {type} m[2]; }};
kernel void run(device const Item* items [[buffer(0)]], device float* dst [[buffer(1)]],
                uint i [[thread_position_in_grid]]) {{
  dst[0] = float(items[1].m[1]{part});
  dst[1] = float(items[1].m[i]{part});
  Item copied = items[i + 1];
  dst[2] = float(copied.m[i + 1]{part});
}}
"""
# The element type, the part read, the struct format of one ``Item`` and how many of its values precede ``m``, then
# the index, in ``m``, of the values that ``m[1]`` and ``m[0]`` read.
CASES = {
    "uint": ("uint", "", "<f2I", 1, (1, 0)),
    "int": ("int", "", "<f2i", 1, (1, 0)),
    "float": ("float", "", "<f2f", 1, (1, 0)),
    "float2": ("float2", ".y", "<f4x4f", 1, (3, 1)),
    "uint4": ("uint4", ".w", "<f12x8I", 1, (7, 3)),
    "structure": ("In", ".b[1]", "<fIffIff", 1, (5, 2)),
}


@pytest.mark.parametrize("case", CASES)
def test_a_loaded_structures_array_members_are_read(tmp_path, case):
    type_name, part, layout, before, (second, first) = CASES[case]
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL.format(type=type_name, part=part))
    code = crosstl.translate(str(path), backend="vulkan", format_output=False)

    if not shutil.which("spirv-as"):
        pytest.skip("spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    count = len(struct.unpack(layout, bytes(struct.calcsize(layout))))
    items = [struct.pack(layout, *range(k, k + count)) for k in (10, 50)]
    _items, dst = _run(tmp_path, env, code, [b"".join(items), bytes(12)])
    start = 50 + before
    assert struct.unpack("<3f", dst) == (start + second, start + first, start + second)
