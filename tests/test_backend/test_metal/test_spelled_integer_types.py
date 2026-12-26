"""C++'s integer types of several words, ``unsigned int`` and ``long int``, in the places Metal takes a type."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.signed_type_spellings import fold_integer_spellings_in_type
from tests.test_translator.test_memory_views import _results

SOURCE = """#include <metal_stdlib>
using namespace metal;
struct S { unsigned int a; short int b; unsigned long int c; };
template <typename T> T pick(device T* v, unsigned int at) { return v[at]; }
template <typename T> T scaled(T v, long int at, unsigned short by) { return v * T(at) + T(by); }
uint kind(unsigned int) { return 1u; }
uint kind(long int) { return 2u; }
kernel void k(device uint* words [[buffer(0)]], device uint* out [[buffer(1)]],
              uint i [[thread_position_in_grid]]) {
    S s;
    s.a = words[1];
    s.b = (short int)words[2];
    s.c = static_cast<unsigned long int>(words[0]);
    out[0] = pick(words, i + 1);
    out[1] = scaled(words[i], 3, 4);
    out[2] = kind(s.a) + 4u * kind((long int)s.b);
    out[3] = uint(s.b) + uint(s.c);
}
"""


def _translate(tmp_path, target):
    path = tmp_path / "k.metal"
    path.write_text(SOURCE)
    return re.sub(r"\s+", " ", crosstl.translate(str(path), backend=target))


def test_metal_writes_its_own_names(tmp_path):
    text = _translate(tmp_path, "metal")
    assert "struct S { uint a; short b; uint64_t c; };" in text
    assert "kind(s.a) + 4u * kind(int64_t(s.b))" in text


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan"])
def test_values(tmp_path, target):
    _words, out = _results(
        tmp_path, target, SOURCE, ".metal", [[5, 7, 11, 0], [0, 0, 0, 0]]
    )
    assert out == [7, 19, 9, 16]


@pytest.mark.parametrize(
    "spelled, name",
    [
        ("unsigned int", "uint"),
        ("const unsigned", "const uint"),
        ("device unsigned char*", "device uchar*"),
        ("vec<unsigned short,3>", "vec<ushort,3>"),
        ("signed long int&", "long&"),
        ("unsigned long long", "unsigned long long"),
        ("unsigned_t", "unsigned_t"),
        ("long intx", "long intx"),
    ],
)
def test_names_of_spelled_types(spelled, name):
    assert fold_integer_spellings_in_type(spelled) == name
