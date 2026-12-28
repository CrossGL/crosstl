"""Mojo output stores a buffer whose declared layout is not Mojo's own as 32-bit words at the declared offsets.

A Mojo ``SIMD`` value is aligned to its size and a three-component vector takes four lanes, so an HLSL
``StructuredBuffer<float3>`` (12-byte stride), a std430 ``{ vec3 p; float w; }`` (w at byte 12) and an MSL
``packed_float3`` buffer have other bytes than the kernel's ``UnsafePointer`` to the element type. Such buffers were
refused (``crosstl/translator/semantics/structured_layouts.py``).
"""

import subprocess

import pytest

import crosstl
from tools.coverage import validators

HLSL = """
struct P { float a; float3 b; float2 c; };
RWStructuredBuffer<P> p : register(u0);
RWStructuredBuffer<float3> v : register(u1);
[numthreads(1, 1, 1)]
void main() {
    P q = p[1];
    q.b.y += 2.0;
    p[0] = q;
    p[0].c.x += p[1].a;
    v[1] = q.b;
    v[1].z *= 2.0;
}
"""

GLSL = """#version 450
layout(local_size_x = 1) in;
struct P { vec3 b; float a; vec2 c; };
layout(std430, binding = 0) buffer Points { P p[]; };
layout(std430, binding = 1) buffer Vectors { vec3 v[]; };
void main() {
    P q = p[1];
    q.b.y += 2.0;
    p[0] = q;
    p[0].c.x += p[1].a;
    v[1] = q.b;
}
"""

METAL = """
#include <metal_stdlib>
using namespace metal;
struct P { packed_float3 b; float a; };
kernel void run(device P* p [[buffer(0)]], device packed_float3* v [[buffer(1)]]) {
    P q = p[1];
    q.b.y += 2.0;
    p[0] = q;
    v[1] = q.b;
}
"""

# Fills both buffers' words with 0.0, 1.0, 2.0 …, runs the kernel on the CPU and prints the words.
HOST = """

def main() raises:
    var first = alloc[UInt32]({first})
    var second = alloc[UInt32]({second})
    for i in range({first}):
        first[i] = bitcast[DType.uint32](Float32(i))
    for i in range({second}):
        second[i] = bitcast[DType.uint32](Float32(i))
    {kernel}(first.unsafe_origin_cast[MutAnyOrigin](), second.bitcast[{element}]().unsafe_origin_cast[MutAnyOrigin]())
    for i in range({first}):
        print(bitcast[DType.float32](first[i]))
    for i in range({second}):
        print(bitcast[DType.float32](second[i]))
"""

DOUBLE_HOST = """

def main() raises:
    var words = alloc[UInt32](12)
    for i in range(12):
        words[i] = 0
    words[7] = 0x40020000
    words[11] = bitcast[DType.uint32](Float32(7.5))
    var results = alloc[Float32](2)
    compute_main(words.unsafe_origin_cast[MutAnyOrigin](), results.unsafe_origin_cast[MutAnyOrigin]())
    print(results[0])
    print(results[1])
"""


def _translate(tmp_path, name, source):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend="mojo", format_output=False)


@pytest.mark.parametrize(
    "name, source, words, element, expected",
    [
        (
            "p.hlsl",
            HLSL,
            (12, 6),
            "UInt32",
            [6, 7, 10, 9, 16, 11, *range(6, 12), 0, 1, 2, 7, 10, 18],
        ),
        (
            "p.comp",
            GLSL,
            (16, 8),
            "SIMD[DType.float32, 4]",
            # Words 6 and 7 pad the element: the kernel leaves them.
            [8, 11, 10, 11, 23, 13, 6, 7, *range(8, 16), 0, 1, 2, 3, 8, 11, 10],
        ),
        (
            "p.metal",
            METAL,
            (8, 6),
            "UInt32",
            [4, 7, 6, 7, *range(4, 8), 0, 1, 2, 4, 7, 6],
        ),
    ],
    ids=["hlsl", "std430", "metal-packed"],
)
def test_a_kernel_reads_and_writes_the_declared_bytes(
    tmp_path, name, source, words, element, expected
):
    code = _translate(tmp_path, name, source)
    kernel = "run" if name.endswith("metal") else "compute_main"
    parameter = "points" if name.endswith("comp") else "p"
    assert f"def {kernel}({parameter}: UnsafePointer[UInt32, MutAnyOrigin]" in code
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo is not installed")
    host = HOST.format(first=words[0], second=words[1], kernel=kernel, element=element)
    path = tmp_path / "host.mojo"
    path.write_text(code + host)
    result = subprocess.run(
        [*mojo, "run", str(path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    values = [float(line) for line in result.stdout.split()]
    assert values[: len(expected)] == expected


def test_a_buffer_with_mojos_own_layout_keeps_its_element_type(tmp_path):
    source = """
struct M { float4x4 m; float4 v; };
StructuredBuffer<M> items : register(t0);
RWStructuredBuffer<float4> results : register(u0);
[numthreads(1, 1, 1)]
void main() { results[0] = mul(items[1].m, items[1].v); }
"""
    code = _translate(tmp_path, "p.hlsl", source)
    assert "items: UnsafePointer[M, MutAnyOrigin]" in code
    assert "results: UnsafePointer[SIMD[DType.float32, 4], MutAnyOrigin]" in code


def test_a_differing_element_with_a_double_is_stored_as_words(tmp_path):
    source = """
struct M { double a; float3 b; float c; };
StructuredBuffer<M> items : register(t0);
RWStructuredBuffer<float> results : register(u0);
[numthreads(1, 1, 1)]
void main() { results[0] = items[1].c; results[1] = (float)items[1].a; }
"""
    code = _translate(tmp_path, "p.hlsl", source)
    # Mojo aligns float3 to 16 bytes, HLSL to 4: the second element starts at byte 24, or word 6.
    assert "items: UnsafePointer[UInt32, MutAnyOrigin]" in code
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo is not installed")
    path = tmp_path / "host.mojo"
    path.write_text(code + DOUBLE_HOST)
    result = subprocess.run(
        [*mojo, "run", str(path)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert [float(line) for line in result.stdout.split()] == [7.5, 2.25]
