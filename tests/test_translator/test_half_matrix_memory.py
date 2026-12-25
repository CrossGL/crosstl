"""Half matrices in buffers and structures, and conversions of ``float`` matrix expressions to them.

SPIR-V, WGSL and GLSL output holds a half as a 32-bit float (docs/source/project-porting.rst). SPIR-V and WGSL output
refused half matrices in memory, though it held half scalars and vectors this way, and every target refused a structure
with one.
"""

from __future__ import annotations

import re
import shutil
import struct

import pytest

import crosstl
from tests.test_translator.test_memory_views import _assembly, _run, _vulkan_runtime
from tools.coverage import lowering

TARGETS = {"vulkan": "spirv", "wgsl": "wgsl"}
KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Entry { half2x2 m; half4 v; };
struct Table { half2x4 rows[2]; };
static half2x4 pick(device const Table* t, int i) { return t->rows[i]; }
kernel void run(device const Entry* entries [[buffer(0)]], constant half4x4* weights [[buffer(1)]],
                device const float2x4* wide [[buffer(2)]], device half2x4* stored [[buffer(3)]],
                device float* out [[buffer(4)]], device const Table* table [[buffer(5)]]) {
  float scale = wide[0][0][0];
  out[0] = entries[1].m[1][0] + entries[1].v.w;
  out[1] = weights[1][2][3];
  half2x4 scaled = half2x4(wide[1] * scale);
  half2x4 mixed = half2x4(-(wide[0] + wide[1]) / 2.0f);
  half2x4 built = half2x4(float2x4(wide[0][1], wide[1][0]) * scale);
  half2 row = half2(float2(1.0f, 2.0f) * float2x2(wide[0][0].xy, wide[1][0].xy));
  out[2] = scaled[1][3]; out[3] = mixed[1][2]; out[4] = built[0][1]; out[5] = row.y;
  stored[1] = pick(table, 1);
  stored[0][1] = half4(1.0h, 2.0h, 3.0h, 4.0h);
  stored[0][0][2] = 9.0h;
  out[6] = (entries[0].m * half2(1.0h, 2.0h)).y;
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_half_matrices_in_memory_are_float_matrices(tmp_path, target):
    path = tmp_path / "kernel.metal"
    path.write_text(KERNEL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert not re.search(r"\bf16(?:mat|vec)", code)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(target)
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    # Two entries of a 2 x 2 matrix and a vector, 8 floats each.
    entries = [float(n) for n in range(16)]
    weights = [float(n) for n in range(100, 132)]
    # 4097 / 2 has no binary16 value; the nearest are 2048 and 2050.
    wide = [0.5, 1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16, 4097]
    table = [float(n) for n in range(200, 216)]
    buffers = [
        struct.pack(f"<{len(values)}f", *values)
        for values in (entries, weights, wide, [0.0] * 16, [0.0] * 7, table)
    ]
    _e, _w, _f, stored, out, _t = _run(
        tmp_path, env, _assembly(TARGETS[target], code), buffers
    )
    assert struct.unpack("<7f", out) == (
        entries[8 + 2] + entries[8 + 7],
        weights[16 + 2 * 4 + 3],
        2048.0,
        -(6 + 16) / 2,
        5 * 0.5,
        10 + 2 * 11,
        1 * 1 + 2 * 3,
    )
    expected = [0, 0, 9, 0, 1, 2, 3, 4, *table[8:]]
    assert list(struct.unpack("<16f", stored)) == expected
