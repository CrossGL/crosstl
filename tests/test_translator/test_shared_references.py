"""Helpers that take references and pointers to memory that several invocations write (MSL sections 4.1 and 5.2).

HLSL and GLSL output declared a ``device T&`` parameter as ``inout``, which copies the object in and out: what other
invocations wrote to the rest of it in the meantime was lost. Pointers to a member of a buffer's element, to a single
workgroup variable and to a uniform structure were refused.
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
PRELUDE = """#include <metal_stdlib>
using namespace metal;
struct S { float a[4]; float4 v; int n; };
"""
REFERENCES = """
void put(device float4& v, uint k, float x) { v[k] = x; }
void put_both(device S& s, uint k, float x) { s.a[k] = x; put(s.v, k, -x); }
void put_shared(threadgroup float4& v, uint k, float x) { v[k] = x; }
void fill(threadgroup float (&values)[16], uint k) { values[k] = float(k) * 2.0f; }
kernel void run(device float4* p [[buffer(0)]], device S* s [[buffer(1)]],
                uint i [[thread_index_in_threadgroup]]) {
  threadgroup float4 t;
  threadgroup float all[16];
  put(p[i / 4], i % 4, float(i) + 1.0f);
  if (i < 8) put_both(s[i / 4], i % 4, float(i) + 1.0f);
  if (i == 8) s[0].n = 7;
  if (i < 4) put_shared(t, i, float(i));
  fill(all, i);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  p[4 + i / 4][i % 4] = t[i % 4] + all[i];
}
"""
POINTERS = """
void put(device float4* v, uint k, float x) { (*v)[k] = x; }
void put_shared(threadgroup float4* v, uint k, float x) { (*v)[k] = x; }
void number(device S* s, int n) { s->n = n; }
void number_shared(threadgroup S* s, uint k, float x) { s->v[k] = x; }
kernel void run(device float4* p [[buffer(0)]], device S* s [[buffer(1)]],
                uint i [[thread_index_in_threadgroup]]) {
  threadgroup float4 t;
  threadgroup float4 u[2];
  threadgroup S r[2];
  put(p + i / 4, i % 4, float(i) + 1.0f);
  if (i < 8) { s[i / 4].a[i % 4] = float(i) + 1.0f; put(&s[i / 4].v, i % 4, -float(i) - 1.0f); }
  if (i == 8) number(s, 7);
  if (i < 4) put_shared(&t, i, float(i));
  if (i < 8) { put_shared(u + i / 4, i % 4, float(i)); number_shared(r + i / 4, i % 4, float(i)); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  p[4 + i / 4][i % 4] = t[i % 4] + u[i / 8][i % 4] + r[i / 8].v[i % 4] + float(2 * i - 8 * (i / 8) - 2 * (i % 4));
}
"""


def _outputs(tmp_path, source, target, buffers):
    path = tmp_path / "kernel.metal"
    path.write_text(PRELUDE + source)
    code = crosstl.translate(
        str(path),
        backend=target,
        format_output=False,
        source_options={"threadgroup_size": (THREADS, 1, 1)},
    )
    if not shutil.which("spirv-as") or not (
        target == "vulkan" or lowering.can_lower(TARGETS[target])
    ):
        pytest.skip(f"the {target} compiler or spirv-as is not installed")
    env = _vulkan_runtime()
    if env is None:
        pytest.skip("no host Vulkan runtime with vkrun")
    assembly = code if target == "vulkan" else execution.as_spirv(TARGETS[target], code)
    assert assembly, code
    return _run(tmp_path, env, assembly, buffers)


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize(
    "source", (REFERENCES, POINTERS), ids=("references", "pointers")
)
def test_helpers_write_shared_memory_in_place(tmp_path, target, source):
    # An element of S takes 48 bytes: four floats, a vector, an integer and padding.
    values, records = _outputs(tmp_path, source, target, [bytes(128), bytes(96)])
    values = struct.unpack("<32f", values)
    assert values[:16] == tuple(float(n) + 1 for n in range(16))
    assert values[16:] == tuple(float(n % 4 + 2 * n) for n in range(16))
    for index in range(2):
        *numbers, n = struct.unpack_from("<8fi", records, 48 * index)
        written = [4.0 * index + k + 1 for k in range(4)]
        assert numbers == [*written, *(-x for x in written)]
        assert n == (0 if index else 7)


@pytest.mark.parametrize("target", TARGETS)
def test_pointers_to_uniform_objects_pass_their_values(tmp_path, target):
    source = """
struct C { float4 v; float4 w[2]; int n; };
float lane(constant C* c, uint k) { return c->v[k] + float(c->n); }
float of(constant float4* w, uint k) { return w[1][k] + w[0].x; }
kernel void run(constant C& c [[buffer(0)]], device float* o [[buffer(1)]],
                uint i [[thread_index_in_threadgroup]]) {
  constant C* p = &c;
  o[i] = i < 4 ? lane(&c, i) : i < 8 ? of(c.w, i - 4) : p->w[1][i % 4];
}
"""
    uniform = struct.pack("<12fi12x", *(float(n) for n in range(12)), 100)
    _uniform, values = _outputs(tmp_path, source, target, [uniform, bytes(64)])
    assert struct.unpack("<16f", values) == (
        *(100.0 + k for k in range(4)),
        *(8.0 + k + 4.0 for k in range(4)),
        *(8.0 + k for k in range(4)),
        *(8.0 + k for k in range(4)),
    )
