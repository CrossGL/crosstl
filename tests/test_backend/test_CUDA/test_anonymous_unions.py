"""Unions without a name in CUDA structures, as llama.cpp's quantized blocks have them.

See :mod:`crosstl.backend.CUDA.anonymous_members`.
"""

import struct

import pytest

import crosstl
from crosstl.backend.CUDA.CudaCrossGLCodeGen import CudaImportRefused
from tests.kernel_value_helpers import kernel_values

WORD = """
struct Word {
    union { float f; unsigned int u; };
    float c;
    __device__ float get() const { return f + c; }
    __device__ void twice() { u = u + 0x00800000u; }
};
"""
BLOCK = """
struct Block { union { float d[2]; half2 ds[2]; int words[8 / 4]; }; int q; };
"""
TYPEDEF = """
typedef struct { union { struct { half d; half m; }; half2 dm; }; int q; } block_q4_1;
"""
WITHOUT_RUST = ["directx", "opengl", "slang", "vulkan", "wgsl"]


def _half2(x, y):
    return struct.unpack("<I", struct.pack("<2e", x, y))[0]


@pytest.mark.parametrize("target", [*WITHOUT_RUST, "rust"])
def test_member_functions_and_lists_reach_the_union(tmp_path, target):
    source = WORD + (
        "__global__ void k(float* o, const Word* w) { int i = blockIdx.x; Word v = w[i]; v.twice(); "
        "Word g = {1.0f, 2.0f}; g.u += 1; o[i] = v.get() + (float) (g.u & 3) + g.c; }"
    )
    # v.f doubles, g.u ends in 1 and g.c is 2.
    buffers = [("f", [0.0] * 2), ("f", [1.5, 10.0, 4.0, 20.0])]
    values = kernel_values(tmp_path, source, target, buffers, 2, suffix=".cu")
    assert values[0] == [16.0, 31.0]


@pytest.mark.parametrize("target", [*WITHOUT_RUST, "rust"])
def test_writes_through_pointers_to_blocks(tmp_path, target):
    source = BLOCK + (
        "__global__ void k(void* out, const float* x) { int i = blockIdx.x; Block* y = (Block*) out; y[i].q = 7 + i; "
        "Block* own = y + i; if (i == 1) { own->ds[1] = make_half2(x[0], x[1]); own->words[0] = 3; } "
        "else { own->d[i] = x[1]; } }"
    )
    buffers = [("I", [0] * 6), ("f", [1.0, 2.5])]
    values = kernel_values(tmp_path, source, target, buffers, 2, suffix=".cu")
    two_and_a_half = struct.unpack("<I", struct.pack("<f", 2.5))[0]
    assert values[0] == [two_and_a_half, 0, 7, 3, _half2(1.0, 2.5), 8]


@pytest.mark.parametrize("target", WITHOUT_RUST)
def test_a_structure_in_the_union_of_a_typedef(tmp_path, target):
    source = TYPEDEF + (
        "__global__ void k(float* o, const block_q4_1* x) { int i = blockIdx.x; const block_q4_1* b = x + i; "
        "half2 dm = b->dm; o[i] = (float) b->d + (float) x[i].m * 2.0f + (float) dm.y * 10.0f + b->q; }"
    )
    buffers = [("f", [0.0] * 2), ("I", [_half2(1.0, 2.0), 3, _half2(4.0, 0.5), 0])]
    values = kernel_values(tmp_path, source, target, buffers, 2, suffix=".cu")
    assert values[0] == [28.0, 10.0]


def _translate(tmp_path, source, target):
    path = tmp_path / "kernel.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "metal"])
def test_unions_stay_unions(tmp_path, target):
    source = WORD + "__global__ void k(float* o, const Word* w) { o[0] = w[0].get(); }"
    code = _translate(tmp_path, source, target)
    assert "union Word_cgl_union0_type {" in code
    assert "this_.cgl_union0.f + this_.c" in code


def test_a_list_without_braces_for_an_array_in_the_union_is_refused(tmp_path):
    source = (
        BLOCK + "__global__ void k(int* o) { Block b = {1.0f, 2.0f, 3}; o[0] = b.q; }"
    )
    with pytest.raises(CudaImportRefused, match="unnamed union of 'Block'"):
        _translate(tmp_path, source, "opengl")


@pytest.mark.parametrize("target", ["vulkan", "mojo", "rust"])
def test_a_union_that_no_kernel_uses_refuses_nothing(tmp_path, target):
    unused = "struct Pair { short a; double b; }; struct Wide { union { Pair p[2]; float f[3]; }; };"
    kernel = "__global__ void k(float* o) { o[0] = 1.0f; }"
    assert "Wide" not in _translate(tmp_path, unused + kernel, target)
    with pytest.raises(Exception, match="union"):
        _translate(
            tmp_path,
            unused + "__global__ void k(Wide* o) { o[0].f[1] = 1.0f; }",
            target,
        )


@pytest.mark.parametrize("target", [*WITHOUT_RUST, "rust"])
def test_an_unnamed_union_of_opencl_shares_its_storage(tmp_path, target):
    source = """
typedef struct { union { int whole; float real; }; int q; } Value;
kernel void k(global int* o, global const Value* v) {
    int i = (int) get_global_id(0);
    Value own = v[i];
    own.real = own.real * 2.0f;
    o[i] = own.whole + v[i].q;
}
"""
    two, three = (struct.unpack("<i", struct.pack("<f", x))[0] for x in (2.0, 3.0))
    buffers = [("i", [0, 0]), ("i", [two, 5, three, 7])]
    values = kernel_values(tmp_path, source, target, buffers, 2, suffix=".cl")
    # Doubling a normal float adds one to its exponent.
    assert values[0] == [two + 0x00800000 + 5, three + 0x00800000 + 7]
