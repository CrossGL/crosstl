"""Data the host supplies to CUDA, HIP, Mojo, Rust and OpenCL C kernels: constant buffers, computed constants, lengths."""

import re

import pytest

import crosstl
from tools.coverage import validators

CONSTANT_BUFFER = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<float> outp : register(u1);
struct Constants {
    %sfloat scale;
    float bias;
};
%sConstantBuffer<Constants> pc%s;
float bias_of(ConstantBuffer<Constants> c) { return c.bias; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    outp[i] = fin[i] * %s.scale + bias_of(%s);
}
"""
SINGLE = CONSTANT_BUFFER % ("", "", "", "pc", "pc")
PUSH_CONSTANT = CONSTANT_BUFFER % ("", "[[vk::push_constant]] ", "", "pc", "pc")
OFFSET = CONSTANT_BUFFER % ("[[vk::offset(16)]] ", "", "", "pc", "pc")
ARRAY = CONSTANT_BUFFER % ("", "", "[3]", "pc[i % 3]", "pc[i % 3]")
TARGETS = ["cuda", "hip", "mojo", "rust", "opencl"]


def _translate(tmp_path, source, target, name):
    path = tmp_path / name
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code
    return code


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("source", [SINGLE, PUSH_CONSTANT])
def test_a_constant_buffer_is_a_structure_the_host_supplies(tmp_path, source, target):
    code = _translate(tmp_path, source, target, "probe.hlsl")
    assert "ConstantBuffer" not in code
    if target in ("cuda", "hip"):
        assert "__constant__ Constants pc;" in code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_constant_buffer_arrays_are_arrays_of_structures(tmp_path, target):
    assert "__constant__ Constants pc[3];" in _translate(
        tmp_path, ARRAY, target, "probe.hlsl"
    )


def test_rust_pads_a_uniform_to_its_member_offsets(tmp_path):
    code = _translate(tmp_path, OFFSET, "rust", "probe.hlsl")
    held = code.split("pub struct Constants_std140 {", 1)[1].split("}", 1)[0]
    # Sixteen bytes of padding put ``scale`` at its offset.
    assert re.findall(r"pub (\w+):", held)[:6] == [
        "_pad0",
        "_pad1",
        "_pad2",
        "_pad3",
        "scale",
        "bias",
    ]


COMPUTED = """RWStructuredBuffer<float> outp : register(u1);
static const float2 table[2] = { float2(1.0, 2.0), float2(3.0, 4.0) };
static const float limit = 2.0 * 3.0;
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) { outp[id.x] = table[id.x & 1].y * limit; }
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_constant_tables_have_static_initializers(tmp_path, target):
    code = _translate(tmp_path, COMPUTED, target, "probe.hlsl")
    assert not re.search(r"^.*table.*make_float2", code, re.M), code


POINTER = """#include <metal_stdlib>
using namespace metal;
float total(device float* p, uint n) { p[n] = p[n] + 1.0f; return p[n] + p[0]; }
kernel void probe(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
  o[i] = total(o + 1, i);
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_helper_reads_and_writes_through_its_pointer(tmp_path, target):
    code = _translate(tmp_path, POINTER, target, "probe.metal")
    assert "p[n] = " in code
    assert "buffer_load" not in code and "buffer_store" not in code


LENGTH = """#version 460
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { uint n; float x[]; } a;
layout(std430, binding = 1) buffer B { float x_length; float o[]; } b;
int size() { return a.x.length(); }
void main() { uint i = gl_GlobalInvocationID.x; if (i < b.o.length()) b.o[i] = float(size()) + b.x_length; }
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_the_host_supplies_the_length_of_a_runtime_array(tmp_path, target):
    code = _translate(tmp_path, LENGTH, target, "probe.comp")
    assert re.search(r"float\* x;\s*int x_length;", code), code
    assert re.search(r"float\* o;\s*int o_length;", code), code
    assert "return a.x_length;" in code
    assert ".length(" not in code


CUDA_CONSTANT_BRACE_VECTOR = """#include <cuda_runtime.h>
constexpr int N = 3;
constexpr int M = N * 2 + 1;
constexpr float S = (float)(M) * 0.5f;
__constant__ float2 V = {1.0f * S, 2.0f * S};

extern "C" __global__ void probe(const float* fin, const int* iin, float* outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    float2 w = make_float2(V.x * fin[i], V.y * fin[i]);
    outp[i] = fin[i] * S + w.y * 16.0f + (float)(M + N) * 256.0f;
}
"""

CUDA_PARTIAL_BRACE_VECTOR = """#include <cuda_runtime.h>
constexpr float S = 3.5f;
__constant__ float2 V = {1.0f * S};

extern "C" __global__ void probe(const float* fin, float* outp) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    outp[i] = V.x * fin[i] + V.y;
}
"""

METAL_DEPENDENT_BRACE_VECTOR = """#include <metal_stdlib>
using namespace metal;
constant uint tile [[function_constant(0)]];
constant float2 scale = {float(tile), 2.0f};

kernel void probe(device float* outp [[buffer(0)]], uint i [[thread_position_in_grid]]) {
    outp[i] = scale.x + scale.y;
}
"""


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_brace_initialized_constant_vectors_reading_constexpr_scalars_stay_static(
    tmp_path, target
):
    code = _translate(tmp_path, CUDA_CONSTANT_BRACE_VECTOR, target, "probe.cu")
    assert "__constant__ float2 V = {" in code, code
    assert "make_float2({" not in code, code


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_partial_and_host_dependent_brace_vectors_unpack_into_constructors(
    tmp_path, target
):
    partial = _translate(tmp_path, CUDA_PARTIAL_BRACE_VECTOR, target, "partial.cu")
    assert "make_float2({" not in partial, partial
    assert "0.0" in partial, partial

    dependent = _translate(
        tmp_path, METAL_DEPENDENT_BRACE_VECTOR, target, "dependent.metal"
    )
    assert (
        "__constant__ unsigned int tile;" in dependent
        or "__constant__ uint tile;" in dependent
    ), dependent
    assert "make_float2({" not in dependent, dependent
    assert "make_float2(" in dependent, dependent
