"""``bool`` values and other one-byte members in the buffers of CUDA, HIP and Metal programs.

A ``bool`` takes one byte in these languages, so a structure's other members start where that puts them. The expected
values are those that clang++ computes for the same source.
"""

import re
import struct

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values

CUDA = """
struct Cell { %s alive; %s old; int age; };
__device__ void flip(bool* m, int i) { m[i] = !m[i]; }
__device__ void set(bool* p) { *p = true; }
__global__ void k(bool* m, Cell* cells, float* o) {
  flip(m, 1);
  set(&m[2]);
  set(m + 3);
  if (cells[1].alive && !cells[1].old) { cells[1].old = m[1]; cells[1].age += m[1]; }
  Cell c = cells[1];
  c.alive = false;
  cells[0] = c;
  o[0] = m[0] + 2 * m[1] + 4 * m[2];
  o[1] = cells[0].age + cells[0].old;
  bool any = m[0];
  any |= m[2];
  o[2] = any;
}
"""
BOOL = CUDA % ("bool", "bool")
BYTE = CUDA % ("unsigned char", "bool")
TARGETS = ["vulkan", "directx", "opengl", "wgsl", "slang"]


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("source", [BOOL, BYTE], ids=["bool", "byte"])
def test_structures_with_bytes_keep_the_layout_of_the_host(
    tmp_path, source, suffix, target
):
    buffers = [("I", [1]), ("I", [0, 0, 1, 5]), ("f", [0.0] * 3)]
    flags, cells, values = kernel_values(
        tmp_path, source, target, buffers, 1, suffix=suffix
    )
    assert flags == [0x01010101]
    assert cells == [0x100, 6, 0x101, 6]
    assert values == [7, 7, 1]


@pytest.mark.parametrize("target", ["metal", "opencl", "rust", "mojo", "cuda", "hip"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_bool_buffers_translate(tmp_path, suffix, target):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(BOOL)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if target == "opencl":
        assert "uchar alive;" in code and "__global uchar* m" in code
    if target == "rust":
        assert "alive: u8" in code and "[u8]" in code


NARROW = """
#include <array>
enum class Tiny : unsigned char { Zero = 0, One = 1, Two = 2 };
enum Small : short { A = -1, B = 300 };
using Word = unsigned short;
using Words = Word[2];
struct Inner { Words values; };
struct Pair { short unsigned int first; char signed second; };
struct Kinds { Tiny kind; Small size; bool flag; int count; };
struct Mixed { Inner inner; char c; int i; std::array<std::array<bool, 2>, 2> flags; };
__device__ Tiny next(Tiny t) {
  switch (t) { case Tiny::Zero: return Tiny::One; case Tiny::One: return Tiny::Two; default: return Tiny::Zero; }
}
__global__ void k(const Pair* pairs, Kinds* kinds, Mixed* mixed, float* o) {
  o[0] = pairs[1].first + pairs[1].second;
  o[1] = int(kinds[1].kind) + kinds[1].count;
  o[2] = kinds[1].size == B ? kinds[1].size : 0;
  o[3] = mixed[0].inner.values[1] + mixed[0].c + mixed[0].i;
  o[4] = mixed[0].flags[1][0] ? 1 : 0;
  mixed[0].c = -3;
  mixed[0].flags[0][1] = true;
  kinds[0].kind = next(kinds[1].kind);
  kinds[0].size = A;
  kinds[0].flag = kinds[1].kind != Tiny::Zero;
}
"""


def _words(data):
    return ("I", list(struct.unpack(f"<{len(data) // 4}I", data)))


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_narrow_members_and_enums_are_where_the_host_puts_them(
    tmp_path, suffix, target
):
    kind = "<Bxh?xxxi"
    buffers = [
        _words(struct.pack("<HbxHbx", 1, 2, 700, -5)),
        _words(struct.pack(kind, 0, 0, False, 0) + struct.pack(kind, 1, 300, True, 40)),
        _words(struct.pack("<HHbxxxi4B", 7, 9, -1, 100, 0, 0, 1, 0)),
        ("f", [0.0] * 5),
    ]
    _pairs, kinds, mixed, values = kernel_values(
        tmp_path, NARROW, target, buffers, 1, suffix=suffix
    )
    assert values == [695, 41, 300, 108, 1]
    data = struct.pack("<6I", *kinds)
    assert struct.unpack(kind, data[:12]) == (2, -1, True, 0)
    assert mixed == _words(struct.pack("<HHbxxxi4B", 7, 9, -3, 100, 0, 1, 1, 0))[1]


@pytest.mark.parametrize("target", ["metal", "rust", "mojo", "cuda", "hip"])
def test_an_enum_with_a_size_is_a_number_of_that_size(tmp_path, target):
    path = tmp_path / "kernel.cu"
    path.write_text(NARROW)
    code = crosstl.translate(str(path), backend=target, format_output=False)
    byte = {"metal": "uchar kind;", "rust": "kind: u8,", "mojo": "kind: UInt8"}
    assert byte.get(target, "unsigned char kind;") in code
    assert not re.search(r"\bTiny\b", code)
