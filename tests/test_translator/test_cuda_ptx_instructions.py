"""Single PTX instructions of CUDA's inline assembly become functions with the instruction's result."""

import struct

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
__device__ unsigned int to_half(float f) {
  union { uint32_t whole; uint16_t halves[2]; } bits;
  bits.whole = 0;
  asm volatile("cvt.rn.f16.f32 %0, %1;\\n" : "=h"(bits.halves[0]) : "f"(f));
  return bits.whole;
}
__global__ void k(unsigned* o, int* s, const unsigned* a, const float* f) {
  unsigned r; int t; float g;
  asm("bfe.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a[0]), "r"(4), "r"(8)); o[0] = r;
  asm("bfe.s32 %0, %1, 4, 8;" : "=r"(t) : "r"(a[1])); s[0] = t;
  asm("lop3.b32 %0, %1, %2, %3, 0xE8;" : "=r"(r) : "r"(a[0]), "r"(a[1]), "r"(a[2])); o[1] = r;
  asm("bfi.b32 %[d], %[x], %[y], 8, 12;" : [d] "=r"(r) : [x] "r"(a[0]), [y] "r"(a[1])); o[2] = r;
  asm("prmt.b32 %0, %1, %2, 0x7180;" : "=r"(r) : "r"(a[0]), "r"(a[1])); o[3] = r;
  asm("mov.b32 %0, %1;" : "=r"(r) : "f"(f[0])); o[4] = r;
  asm("add.u32 %0, %0, %1;" : "+r"(r) : "r"(a[2])); o[5] = r;
  o[6] = to_half(f[1]);
  asm("mov.f32 %0, %1;" : "=f"(g) : "r"(a[3])); o[7] = (unsigned) g;
  asm volatile("mad.hi.u32 %0, %1, %2, %3;" : "=r"(r) : "r"(a[0]), "r"(a[1]), "r"(5)); o[8] = r;
  asm("shf.l.clamp.b32 %0, %1, %2, 12;" : "=r"(r) : "r"(a[0]), "r"(a[1])); o[9] = r;
  asm("shl.b32 %0, %1, 40;" : "=r"(r) : "r"(a[0])); o[10] = r;
}
"""
A = [0x9ABCDEF7, 0x12345F68, 0x0F1E2D3C, 0x42F60000]
F = [1.5, 0.1]


def _bits(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def _permuted(low, high, selection):
    source = struct.pack("<II", low, high)
    chosen = []
    for position in range(4):
        choice = selection >> 4 * position & 15
        byte = source[choice & 7]
        chosen.append((255 if byte & 128 else 0) if choice & 8 else byte)
    return struct.unpack("<I", bytes(chosen))[0]


def _expected():
    a, b, c, _ = A
    field = b >> 4 & 0xFF
    inserted = (b & ~(0xFFF << 8)) | (a & 0xFFF) << 8
    unsigned = [
        a >> 4 & 0xFF,
        a & b | a & c | b & c,
        inserted,
        _permuted(a, b, 0x7180),
        _bits(F[0]),
        (_bits(F[0]) + c) & 0xFFFFFFFF,
        struct.unpack("<H", struct.pack("<e", F[1]))[0],
        123,
        (a * b >> 32) + 5,
        (b << 12 | a >> 20) & 0xFFFFFFFF,
        0,
    ]
    return unsigned, [field - 256 if field & 128 else field]


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_the_instructions_give_their_results(tmp_path, target):
    buffers = [("I", [0] * 11), ("i", [0]), ("I", A), ("f", F)]
    out, signed, *_ = kernel_values(tmp_path, SOURCE, target, buffers, 1, suffix=".cu")
    assert (out, signed) == _expected()


@pytest.mark.parametrize("target", ["metal", "cuda", "hip", "opencl", "mojo"])
def test_the_instructions_reach_the_other_targets(tmp_path, target):
    path = tmp_path / "k.cu"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert "asm" not in code.replace("cgl_asm", "")


@pytest.mark.parametrize(
    "assembly",
    [
        '"vote.ballot.b32 %0, %1;" : "=r"(r) : "r"(a[0])',
        '"add.u32 %0, %1, %2; add.u32 %0, %0, %2;" : "=r"(r) : "r"(a[0]), "r"(a[1])',
        '"@%p1 add.u32 %0, %1, %2;" : "=r"(r) : "r"(a[0]), "r"(a[1])',
        '"mov.u32 %0, %%clock;" : "=r"(r)',
    ],
)
def test_other_assembly_is_still_refused(tmp_path, assembly):
    path = tmp_path / "k.cu"
    path.write_text(
        "__global__ void k(unsigned* o, const unsigned* a) {\n"
        f"  unsigned r; asm({assembly}); o[0] = r;\n}}\n"
    )
    with pytest.raises(Exception, match="inline"):
        crosstl.translate(str(path), backend="directx", format_output=False)
