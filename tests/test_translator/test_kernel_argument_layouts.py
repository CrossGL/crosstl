"""The bytes of the plain values that a CUDA or HIP kernel takes.

The host passes them at their C offsets: a ``float3`` takes 12 bytes at an alignment of four, a structure is as long as
its members, and a ``bool`` is one byte. std140, the default of a constant block, moves all three.
"""

import re
import struct

import pytest

import crosstl
from crosstl.backend.CUDA.buffer_layout_import import KernelBufferLayoutError
from tests.kernel_value_helpers import kernel_values

VALUE_TARGETS = ["vulkan", "directx", "wgsl", "slang"]
# Name -> (kernel, the bytes of its arguments, what it stores). GLSL gives each argument a block of its own, so only the
# kernels with one argument take the same bytes there.
KERNELS = {
    "vectors": (
        """struct S { float a; float3 b; int c; float f[2]; int2 g; };
__global__ void k(int* o, S s, float3 v) {
    o[0] = s.c + (int)s.b.y + (int)v.y + (int)s.f[1] + s.g.y;
}""",
        struct.pack("<4fi2f4x2i3f", 1, 2, 3, 4, 1000, 5, 60, 7, 800, 1, 20000, 3),
        21863,
    ),
    "flags": (
        """struct S { bool on; int x; float3 b; };
__global__ void k(int* o, S s) { o[0] = s.on ? s.x + (int)s.b.z : -1; }""",
        struct.pack("<4Bi3f", 1, 255, 255, 255, 7, 1, 2, 30),
        37,
    ),
    "nested": (
        """struct T { float3 e; }; struct S { T t[2]; int q; };
__global__ void k(int* o, S s) { o[0] = s.q + (int)s.t[1].e.x; }""",
        struct.pack("<6fi", 1, 2, 3, 4, 5, 6, 70),
        74,
    ),
    "bytes": (
        """struct S { bool a; bool b[3]; unsigned char c; bool d; short e; };
__global__ void k(int* o, S s, unsigned char m) {
    int n = 0;
    for (int i = 0; i < 3; i++) n += s.b[i] ? 1 << i : 0;
    o[0] = n + (s.a ? 100 : 0) + s.c * 1000 + (s.d ? 10 : 0) + s.e + m;
}""",
        struct.pack("<6BhB", 1, 1, 0, 2, 5, 1, -3, 7),
        5119,
    ),
}


@pytest.mark.parametrize("target", [*VALUE_TARGETS, "opengl", "rust"])
@pytest.mark.parametrize("name", list(KERNELS))
def test_values(tmp_path, name, target):
    source, raw, expected = KERNELS[name]
    if target == "opengl" and name in ("vectors", "bytes"):
        pytest.skip("GLSL gives each argument its own block")
    raw += bytes(-len(raw) % 16)
    words = list(struct.unpack(f"<{len(raw) // 4}I", raw))
    buffers = [("I", [0]), ("I", words)]
    stored = kernel_values(tmp_path, source, target, buffers, 1, suffix=".cu")
    assert list(stored[0]) == [expected]


def translate(tmp_path, source, target, suffix=".cu"):
    path = tmp_path / f"k{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_small_floats_share_a_word(tmp_path):
    source = """__global__ void k(float* o, int n, __nv_bfloat16 v, __half h, float s) {
    o[0] = __bfloat162float(v) * s + __half2float(h) + n;
}"""
    raw = struct.pack(
        "<iHHfI", 5, 0x4040, 0x3800, 2.0, 0
    )  # 3.0 as bfloat16, 0.5 as binary16
    words = list(struct.unpack("<4I", raw))
    for target in VALUE_TARGETS:
        stored = kernel_values(
            tmp_path, source, target, [("f", [0]), ("I", words)], 1, suffix=".cu"
        )
        assert list(stored[0]) == [11.5]
    code = re.sub(r"\s+", " ", translate(tmp_path, source, "metal"))
    assert "{ int n; bfloat v; half h; float s; };" in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_metal_packs_the_vectors(tmp_path, suffix):
    code = translate(tmp_path, KERNELS["vectors"][0], "metal", suffix)
    assert code.count("packed_float3") == 2


@pytest.mark.parametrize("target", ["cuda", "hip", "mojo"])
def test_kernels_keep_their_arguments(tmp_path, target):
    code = translate(tmp_path, KERNELS["vectors"][0], target)
    assert "packed" not in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_arguments_that_std140_keeps_are_not_marked(tmp_path, suffix):
    source = "__global__ void k(float* o, float a, float2 b, float4 c, int n) { o[n] = a + b.x + c.y; }"
    assert "buffer_layout" not in translate(tmp_path, source, "cgl", suffix)


def test_an_alignment_that_no_block_has_is_refused(tmp_path):
    source = """struct alignas(16) S { float a; };
__global__ void k(float* o, int n, S s) { o[0] = s.a + n; }"""
    with pytest.raises(KernelBufferLayoutError, match="arguments"):
        translate(tmp_path, source, "wgsl")


def test_opencl_packs_a_structure_of_a_cuda_host(tmp_path):
    """OpenCL C pads a ``float3`` to 16 bytes, so its structure has the packed form of the vector and flag bytes."""
    source = """struct S { bool on; float3 b; int c; };
__global__ void k(int* o, S s) { float3 v = s.b; o[0] = s.on ? s.c + (int)v.y : 0; }"""
    code = translate(tmp_path, source, "opencl")
    assert "cgl_packed_float3 b;" in code
    assert "uchar on;" in code
    assert "cgl_unpack_float3(s.b)" in code


def test_opencl_keeps_its_own_structures(tmp_path):
    source = """typedef struct { float a; float3 b; int c; } S;
kernel void k(global int* o, S s) { float3 t = s.b; o[0] = (int)t.y + s.c; }"""
    assert "packed" not in translate(tmp_path, source, "opencl", ".cl")


@pytest.mark.parametrize("name", list(KERNELS))
def test_rust_reads_what_uniform_rules_do_not_allow_from_words(tmp_path, name):
    source, raw, _ = KERNELS[name]
    code = translate(tmp_path, source, "rust")
    # A single argument may keep its own name. Its backing array must
    # still cover exactly the host bytes rounded up to a uniform slot.
    slots = (len(raw) + 15) // 16
    assert re.search(
        rf"pub struct k_Args \{{\s*pub \w+: \[UVec4; {slots}\],\s*\}}", code
    )
