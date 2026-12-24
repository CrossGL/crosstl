"""A component of a vector in ``device`` or ``threadgroup`` memory is written alone (MSL section 2.2.1).

The Metal importer read the vector (or the whole structure or matrix around it), changed one component of the copy and
wrote the copy back. Threads that wrote the other components of the same vector lost their writes, in the output for
every target.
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
THREADS = 16
KERNEL = """#include <metal_stdlib>
using namespace metal;
struct Record { float4 v; int4 n[2]; float f; };
static void put(device float4* q, uint k, float x) { q[k / 4][k % 4] = x; }
kernel void run(device float4* p [[buffer(0)]], device float2x4* m [[buffer(1)]],
                device Record* r [[buffer(2)]], device float4* o [[buffer(3)]],
                uint i [[thread_index_in_threadgroup]]) {
  threadgroup float4 t[4];
  p[i / 4][i % 4] = i + 1;
  m[i / 8][(i / 4) % 2][i % 4] = float(i) + 0.5f;
  if (i < 4) r[0].v[i] += float(i);
  if (i < 8) r[1].n[i / 4][i % 4] = int(i) - 3;
  if (i < 8) r[1].n[i / 4][i % 4]++;
  t[i / 4][i % 4] = float(i) * 2.0f;
  t[i / 4][i % 4] *= 3.0f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  o[i / 4][i % 4] = t[i / 4][i % 4];
  put(o + 4, i, float(i));
  device float4* w = o + 8;
  float previous = w[i / 4][i % 4]--;
  if (i == 5) r[0].f = previous;
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(source)
    return crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": (THREADS, 1, 1)},
    )


@pytest.mark.parametrize("target", TARGETS)
def test_threads_write_the_components_of_one_vector(tmp_path, target):
    code = _translate(tmp_path, KERNEL, target)
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(TARGETS[target])
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(TARGETS[target], code)
    assert assembly, code
    # A record is a vector, two vectors, a scalar and 12 bytes of padding: 16 words.
    buffers = [bytes(64), bytes(64), bytes(128), struct.pack("<48f", *range(48))]
    p, m, r, o = _run(tmp_path, env, assembly, buffers)
    threads = range(THREADS)
    assert list(struct.unpack("<16f", p)) == [i + 1 for i in threads]
    assert list(struct.unpack("<16f", m)) == [i + 0.5 for i in threads]
    assert struct.unpack_from("<4f", r) == (0, 1, 2, 3)
    assert struct.unpack_from("<f", r, 48) == (32 + 5,)
    assert struct.unpack_from("<8i", r, 64 + 16) == tuple(range(-2, 6))
    assert list(struct.unpack("<48f", o)) == [
        *(6 * i for i in threads),
        *threads,
        *(32 + i - 1 for i in threads),
    ]


def test_the_importer_names_the_component(tmp_path):
    code = _translate(tmp_path, KERNEL, "crossgl")
    for line in (
        "p[i / 4][i % 4] = i + 1;",
        "m[i / 8][i / 4 % 2][i % 4] = float(i) + 0.5f;",
        "r[0].v[i] += float(i);",
        "r[1].n[i / 4][i % 4]++;",
        "t[i / 4][i % 4] *= 3.0f;",
        "float previous = w[i / 4][i % 4]--;",
    ):
        assert line in code
    assert "_set" not in code and "_assign" not in code


def test_components_of_16_bit_vectors_take_their_own_type(tmp_path):
    source = """#include <metal_stdlib>
using namespace metal;
kernel void run(device short4* s [[buffer(0)]], uint i [[thread_index_in_threadgroup]]) {
  s[i / 4][i % 4] = int(i) - 40000;
}
"""
    hlsl = _translate(tmp_path, source, "directx")
    assert "s[(i / 4)][(i % 4)] = int16_t((int(i) - 40000));" in hlsl
