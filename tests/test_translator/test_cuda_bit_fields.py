"""Bit-fields of CUDA and HIP structures hold the bits that C++ gives them, in values and in buffers.

The expected values are those that clang++ computes for the same source.
"""

import struct

import pytest

import crosstl
from crosstl.backend.HIP.HipCrossGLCodeGen import HipRecordSemanticError
from crosstl.backend.import_refusals import ImportRefused
from tests.kernel_value_helpers import kernel_values

VALUES = """
struct F { int a : 3; unsigned b : 5; int c; unsigned long long d : 40; bool e : 1; };
struct H { unsigned lo : 4, hi : 4; __device__ H(unsigned v) : lo(v), hi(v >> 4) {} __device__ void bump() { lo++; hi += 3; } __device__ unsigned pack() const { return lo | (hi << 4); } };
__device__ void set(F& f, int v) { f.a = v; f.b = v; }
__global__ void k(float* o) {
  F f; f.a = 9; f.b = 33; f.c = 100; f.d = (1ull << 41) + 5; f.e = 2;
  o[0] = f.a; o[1] = f.b; o[2] = f.c; o[3] = f.d; o[4] = f.e;
  f.a = 5; o[5] = f.a; f.b -= 2; o[6] = f.b; set(f, 14); o[7] = f.a * 100 + f.b;
  H h(0xEFu); h.bump(); o[8] = h.pack(); F g = {12, 40, 7}; o[9] = g.a + g.b * 10; f.a = 7; o[10] = f.a; f.a++; o[11] = f.a; f.a--; o[12] = f.a; F* p = &g; p->b = 65; o[13] = g.b;
}
"""
PLACES = """
enum Kind { KA, KB, KC };
struct alignas(8) P { unsigned a : 4, b : 28; int c : 12; int : 4; unsigned d : 16; float x; unsigned long long m : 52, e : 12; };
struct Q { Kind kind : 2; unsigned n : 6; short s; P p; bool f : 1, g : 1; };
template <typename T> struct B { T v; unsigned lo : 5, hi : 11; __device__ B& set(unsigned x) { lo = x; hi = x >> 5; return *this; } };
__device__ P make(unsigned a) { P p{a, 7u, -5, 9u, 1.5f, (1ull << 45) + a, 3}; return p; }
__device__ float neg(const P& p) { return p.c - p.a; }
__global__ void k(float* o) {
  P p = make(21); o[0] = p.a; o[1] = p.b; o[2] = p.c; o[3] = p.d; o[4] = p.m >> 40; o[5] = p.e; o[6] = neg(p);
  p.c = p.c * 1000; o[7] = p.c; p.d = 70000; o[8] = p.d; p.b <<= 27; o[9] = p.b; p.e--; --p.e; o[10] = (p.e ^ 0xfff) + sizeof(P);
  Q q[2]; for (int i = 0; i < 2; i++) { q[i].n = 63 + i; q[i].kind = i ? KC : KB; q[i].p = p; q[i].p.a = i + 3; q[i].f = i; q[i].g = !q[i].f; }
  o[11] = q[1].n * 10 + q[1].kind * 100 + q[0].n + q[1].p.a * 1000 + q[1].g; B<float> b; b.v = 1; b.set(0xffff); b.hi -= 5; o[12] = b.hi + b.lo * 10000; o[13] = sizeof(Q) + (b.lo - 32 < 0 ? 1000 : 0) + (q[0].kind == KB);
}
"""
BUFFERS = """
struct Node { unsigned axis : 2; unsigned left : 30; float split; int count : 20; int kind : 12; };
struct Slot { unsigned char tag : 3, on : 1; unsigned short id; unsigned a : 1; };
__global__ void k(const Node* n, Node* w, float* o) { int i = threadIdx.x;
  if (i == 0) { o[0] = n[0].axis; o[1] = n[0].left; o[2] = n[1].split; o[3] = n[1].count; o[4] = n[1].kind;
  w[0] = n[1]; w[0].left = 12345; w[0].count++; w[0].kind = n[0].kind - 1; o[5] = sizeof(Slot); o[6]=sizeof(Node); } }
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (VALUES, [1, 1, 100, 5, 1, -3, 31, -186, 16, 76, -1, 0, -1, 1]),
        (
            PLACES,
            [5, 7, -5, 9, 32, 3, -10, -904, 4464, 1 << 27, 4118, 4263, 312042, 1041],
        ),
    ],
    ids=["values", "places"],
)
def test_values_equal_cpp(tmp_path, source, expected, target, suffix):
    if target == "wgsl" and source is PLACES:
        pytest.skip("WGSL output cannot write the 64-bit field of a returned structure")
    buffers = [("f", [0.0] * 14)]
    assert (
        list(kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)[0])
        == expected
    )


def _node(axis, left, split, count, kind):
    first = axis | (left & 0x3FFFFFFF) << 2
    last = count & 0xFFFFF | (kind & 0xFFF) << 20
    return struct.unpack("<III", struct.pack("<IfI", first, split, last))


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl", "slang"])
def test_a_buffer_keeps_the_bits_of_the_host(tmp_path, target, suffix):
    nodes = [*_node(1, 99, 0.5, -7, 5), *_node(3, 2**30 - 1, 2.5, -(2**19), -2048)]
    buffers = [("I", nodes), ("I", [0] * 6), ("f", [0.0] * 7)]
    _, written, values = kernel_values(
        tmp_path, BUFFERS, target, buffers, 1, suffix=suffix
    )
    assert list(values) == [1, 99, 2.5, -(2**19), -2048, 8, 12]
    assert tuple(written[:3]) == _node(3, 12345, 2.5, 1 - 2**19, 4)


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    ("record", "statement", "reason"),
    [
        (
            "struct S { int a : 3; };",
            "S s; o[0] = (s.a = 9);",
            "used in one expression",
        ),
        (
            "struct __attribute__((packed)) S { int a : 3; char b; };",
            "S s; s.a = 1;",
            "bit-field",
        ),
        (
            "struct S { int a : 3; int : 29; int : 32; float b; };",
            "S s; s.a = 1;",
            "unnamed bits",
        ),
    ],
    ids=["used-assignment", "packed", "unnamed-word"],
)
def test_what_no_word_expresses_is_refused(tmp_path, record, statement, reason, suffix):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(f"{record}\n__global__ void k(float* o) {{ {statement} }}\n")
    with pytest.raises(
        (ImportRefused, HipRecordSemanticError), match=f"{reason}|bitfield member"
    ):
        crosstl.translate(str(path), backend="cgl", format_output=False)
