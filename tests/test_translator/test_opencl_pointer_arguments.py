"""Pointers to buffers, workgroup and private memory passed to functions in OpenCL C output."""

from __future__ import annotations

import pytest

import crosstl
from tools.coverage import validators

CUDA = """struct P { float x; int n; };
__device__ float sum(const float* v, int n) { float s = 0.0f; for (int i = 0; i < n; ++i) s += v[i]; return s; }
__device__ void put(float* to, float v) { *to = v; }
__device__ int pick(const P* p, int i) { return p[i].n + (p + 1)->n; }
extern "C" __global__ void k(float* o, const float* a, const P* p, int n) {
  float t[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  __shared__ float g[8];
  put(&g[threadIdx.x], a[0]);
  __syncthreads();
  put(o + 1, sum(a, n) + sum(t, 4) + sum(g, 8) + (float)pick(p, 0));
  put(&t[1], sum(&a[2], 1));
  o[0] = t[1];
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
struct P { float x; int n; };
float total(const device float* v, int n) { float s = 0; for (int i = 0; i < n; ++i) s += v[i]; return s; }
float pair(threadgroup const float* v) { return v[0] + v[1]; }
void put(device float* to, float v) { *to = v; }
void bump(thread float* to) { *to += 1.0; }
kernel void k(device float* o [[buffer(0)]], const device float* a [[buffer(1)]],
              const device P* p [[buffer(2)]], uint i [[thread_index_in_threadgroup]]) {
  threadgroup float g[4];
  float t[2] = {0, 1};
  g[i] = a[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  bump(&t[1]);
  put(o + 1, total(a, 3) + pair(g) + t[1]);
  put(&o[2], total(&a[1], 2) + p->x + (p + 1)->x);
}
"""


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="opencl", format_output=False)


@pytest.mark.parametrize("source, suffix", [(CUDA, "cu"), (METAL, "metal")])
def test_functions_take_pointers_to_every_memory(tmp_path, source, suffix):
    code = _translate(tmp_path, source, suffix)
    # Metal's pointer into one buffer becomes the index of its first element.
    assert ("(&a[" if suffix == "cu" else "total(1, 2, a)") in code
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log


def test_a_write_to_a_read_only_buffer_is_refused(tmp_path):
    source = """shader s { compute { buffer readonly float* a @binding(0); void main() { a[0] = 1.0; } } }"""
    with pytest.raises(ValueError, match="read-only"):
        _translate(tmp_path, source, "cgl")


@pytest.mark.parametrize(
    "body",
    [
        "values[i] = v;",
        "through(values, i, v);",
        "ptr<float> moved = values; moved[i] = v;",
    ],
)
def test_a_function_that_writes_takes_no_read_only_buffer(tmp_path, body):
    source = f"""shader s {{ compute {{
        readonly buffer float* a @binding(0);
        void through(buffer float* to, int i, float v) {{ to[i] = v; }}
        void store(buffer float* values, int i, float v) {{ {body} }}
        void main() {{ store(a, 0, 1.0); }} }} }}"""
    with pytest.raises(ValueError, match="pointer argument of 'store'"):
        _translate(tmp_path, source, "cgl")
