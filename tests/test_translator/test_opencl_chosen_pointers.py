"""OpenCL C output of pointers a condition chooses, and of pointers into read-only memory."""

import pytest

import crosstl
from tools.coverage import validators

KERNEL = """#include <metal_stdlib>
using namespace metal;
kernel void k(device float* a [[buffer(0)]], device float* b [[buffer(1)]],
              const device float* c [[buffer(2)]], constant float* d [[buffer(3)]],
              uint i [[thread_position_in_grid]]) {
    float t[4] = {1, 2, 3, 4};
    float u[4] = {5, 6, 7, 8};
    %s
}
"""


def opencl(tmp_path, body):
    path = tmp_path / "k.metal"
    path.write_text(KERNEL % body, encoding="utf-8")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize(
    "body, declared",
    [
        ("device float* p = i > 2 ? a : b; p[i] = 1;", "__global float* p = "),
        (
            "const device float* p = i > 2 ? c : a + 1; b[i] = p[i];",
            "__global const float* p = ",
        ),
        ("const device float* p = c; b[i] = p[i];", "__global const float* p = c"),
        ("thread float* p = i > 2 ? t : u; b[i] = p[1];", "    float* p = "),
        ("thread float* p = i > 2 ? &t[1] : &u[2]; *p = 3; b[i] = t[1];", " float* p"),
        ("device float* p = a; p = i > 2 ? a : b; p[i] = 1;", "__global float* p = a"),
    ],
)
def test_a_pointer_local_keeps_its_memory(tmp_path, body, declared):
    assert declared in opencl(tmp_path, body)


def test_pointers_into_different_memory_are_refused(tmp_path):
    source = """shader S {
        RWStructuredBuffer<float> b @register(u0);
        shared float w[4];
        compute { @numthreads(1, 1, 1) void main() { float* p = b[0] > 1.0 ? &b[0] : &w[1]; b[1] = *p; } }
    }"""
    path = tmp_path / "s.cgl"
    path.write_text(source, encoding="utf-8")
    with pytest.raises(ValueError, match="pointers to different memory"):
        crosstl.translate(str(path), backend="opencl", format_output=False)


VIEWS = {
    "cu": (
        """struct In { const float* src; int off; };
struct Out { In first; float* dst; };
__device__ void put(Out& o, int i) { o.dst[i] = o.first.src[i + o.first.off]; o.dst++; }
__global__ void k(const float* a, float* b) {
    Out o; o.first.src = a; o.first.off = 1; o.dst = b; put(o, 0); put(o, 1);
}
"""
    ),
    "cl": (
        """typedef struct { __global float* d; uint n; } V;
float total(V v) { float s = 0; for (uint i = 0; i < v.n; i++) s += v.d[i]; return s; }
__kernel void k(__global float* a, __global float* b) {
    V v; v.d = a; v.n = 4; b[0] = total(v); V w = {b, 2}; w.d[1] = 3;
}
"""
    ),
    "metal": (
        """#include <metal_stdlib>
using namespace metal;
struct V { device float* d; uint n; };
static float first(V v) { return v.d[v.n]; }
kernel void k(device float* a [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    V v; v.d = a; v.n = 4; a[i] = first(v);
}
"""
    ),
}


@pytest.mark.parametrize("suffix", sorted(VIEWS))
def test_a_structure_that_holds_pointers_is_split(tmp_path, suffix):
    path = tmp_path / f"view.{suffix}"
    path.write_text(VIEWS[suffix], encoding="utf-8")
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    if validators.available("opencl"):
        verdict = validators.validate("opencl", code, "compute")
        assert verdict.accepted, verdict.log
    for structure in code.split("typedef struct ")[1:]:
        assert "*" not in structure.split("}")[0]
