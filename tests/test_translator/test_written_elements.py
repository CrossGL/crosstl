"""Assignments and steps used as values in buffers whose elements another language lays out differently.

``packed_float3`` members give a structure other offsets than most targets do, so its buffer holds plain words there.
"""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

TARGETS = ("vulkan", "directx", "opengl", "wgsl", "slang")

HEADER = """#include <metal_stdlib>
using namespace metal;
struct V { packed_float3 pos; float w; packed_float2 uv; int n; uint c; };
struct S { float a; packed_float3 b; };
static float twice(float x) { return x * 2.0f; }
static float3 sum(float3 a, float3 b) { return a + b; }
"""

KERNEL = """kernel void k(device V* s [[buffer(0)]], device float* o [[buffer(1)]], device S* q [[buffer(2)]],
                  uint i [[thread_position_in_grid]]) {"""

CASES = {
    "chains": (
        """s[0].pos = s[1].pos = packed_float3(1.0f, 2.0f, 3.0f);
        o[0] = s[0].pos[2] + s[1].pos[1];
        q[0].b = q[1].b = s[2].pos;
        o[1] = q[0].b[0] + (q[1].a = q[0].a = 3.0f) + q[1].b[2];""",
        [5.0, 45.0],
    ),
    "counters": (
        """o[s[0].n++] = 40.0f; o[s[0].n++] = 41.0f; o[++s[0].n] = 42.0f;
        o[s[0].n--] = 43.0f; o[--s[0].n] = 44.0f; o[0] = float(s[0].n);""",
        [2.0, 40.0, 44.0, 0.0, 43.0],
    ),
    "conditions": (
        """if ((s[0].w = 5.0f) > 1.0f) o[0] = s[0].w;
        if (s[1].n > 3 && (s[1].n -= 2) > 3 && s[1].n-- > 0) o[1] = float(s[1].n);
        o[2] = s[1].n > 3 ? (s[1].w = 7.0f) : (s[1].w = 9.0f);
        o[3] = s[1].w;""",
        [5.0, 3.0, 9.0, 9.0],
    ),
    "loops": (
        """int turns = 0;
        while (s[2].n-- > 0) turns++;
        for (s[2].n = 0; (s[2].n += 2) < 9; s[2].w += 1.0f) turns += 10;
        o[0] = float(turns); o[1] = float(s[2].n); o[2] = s[2].w;
        do { turns++; } while (++s[3].n < 3);
        o[3] = float(turns);""",
        [43.0, 10.0, 27.0, 46.0],
    ),
    "lanes": (
        """o[0] = twice(s[2].pos.y = 5.0f) + s[2].pos.y;
        float2 u = (s[1].uv += float2(1.0f, 2.0f));
        o[1] = u.x + s[1].uv.y;
        float3 v = sum(s[2].pos *= 2.0f, s[3].pos = packed_float3(1.0f));
        o[2] = v.x + v.y * 10.0f + v.z * 100.0f;
        o[3] = (s[3].c = 7u) == 7u ? float(s[3].c <<= 2) : 0.0f;
        o[4] = (s[0].uv.yx = float2(8.0f, 9.0f)).x * 10.0f + s[0].uv.x;""",
        [15.0, 32.0, 41.0 + 110.0 + 4500.0, 28.0, 89.0],
    ),
}


def _word(value):
    return struct.unpack("I", struct.pack("f", value))[0]


def _elements():
    """Four ``V``: ``pos``, ``w`` and ``uv`` count from ten times the index on, ``n`` is 1, 6, 3 and 0."""
    words = []
    for index, count in enumerate((1, 6, 3, 0)):
        words += [_word(index * 10.0 + lane) for lane in range(6)] + [count, index]
    return words


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("case", CASES)
def test_written_elements_are_values(tmp_path, case, target):
    body, expected = CASES[case]
    buffers = [("I", _elements()), ("f", [0.0] * 6), ("f", [0.5] * 8)]
    source = f"{HEADER}{KERNEL} {body} }}"
    values = kernel_values(tmp_path, source, target, buffers, 1)
    assert values[1][: len(expected)] == expected


VECTORS = """kernel void k(device packed_float3* t [[buffer(0)]], device float* o [[buffer(1)]]) {
  t[0] = t[1] = t[2];
  o[0] = t[0].x + t[1].y;
  o[1] = (t[3] = packed_float3(8.0f)).z * 2.0f;
  o[2] = (t[1].z = 4.0f) + t[1].z;
}"""


@pytest.mark.parametrize("target", TARGETS)
def test_written_packed_vectors_are_values(tmp_path, target):
    buffers = [("f", [float(lane) for lane in range(12)]), ("f", [0.0] * 3)]
    values = kernel_values(
        tmp_path, HEADER + VECTORS, target, buffers, 1, dx_layout=target == "directx"
    )
    assert values[1] == [13.0, 16.0, 8.0]
    assert values[0] == [6.0, 7.0, 8.0, 6.0, 7.0, 4.0, 6.0, 7.0, 8.0, 8.0, 8.0, 8.0]


KERNELS = """
kernel void first(device V* s [[buffer(0)]], device float* o [[buffer(1)]]) { o[s[0].n++] = 1.0f; }
kernel void second(device V* s [[buffer(2)]], device float* o [[buffer(3)]]) { o[0] = float(--s[1].n); }
kernel void third(device V* s [[buffer(0)]], device float* o [[buffer(1)]]) { s[0].n++; o[0] = s[0].w; }
"""


def test_wgsl_declares_the_buffers_of_each_kernel_at_its_bindings(tmp_path):
    path = tmp_path / "kernels.metal"
    path.write_text(HEADER + KERNELS)
    code = crosstl.translate(str(path), backend="wgsl", format_output=False)
    for binding in range(4):
        assert f"@group(0) @binding({binding})" in code
    if not validators.available("wgsl"):
        pytest.skip("needs a WGSL compiler")
    verdict = validators.validate("wgsl", code, "compute")
    assert verdict.accepted, verdict.log
