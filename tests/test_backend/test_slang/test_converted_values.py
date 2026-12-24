"""Slang's implicit conversions, bit casts, empty structures and constrained extensions.

The expected values are those the SPIR-V of Slang's own compiler gives on the same buffers.
"""

import pytest

import crosstl
from tests.test_translator.test_memory_views import _results

MAIN = '[shader("compute")][numthreads(1, 1, 1)] void main() '

PROGRAMS = {
    "reference_arguments": (
        """RWStructuredBuffer<int> o;
void next(inout int v) { v -= 9; } void put(out uint k, float x) { k = uint(x) + 1; }
int both(inout uint a, inout int b) { a += 2; b -= 3; return int(a) * b; }
"""
        + MAIN
        + """{ uint c = 20; next(c); o[0] = int(c); int k; put(k, 4.5); o[1] = k; int r = both(k, c); o[2] = r;
    o[3] = int(c) + k; next(o[4]); if (c > 2) { next(c); } o[5] = int(c); }""",
        [11, 5, 56, 15, -9, -1],
        ("vulkan", "slang", "wgsl"),
    ),
    "wide_and_narrow_bit_casts": (
        "RWStructuredBuffer<uint> o;" + MAIN + """{
    double d = double(o[0]) + 0.5; uint64_t l = bit_cast<uint64_t>(d); int64_t s = bit_cast<int64_t>(d);
    o[1] = uint(l >> 32); o[2] = uint(bit_cast<double>(l) + bit_cast<double>(s));
    half h = half(-2.5); uint16_t k = bit_cast<uint16_t>(h); int16_t n = bit_cast<int16_t>(h);
    o[3] = uint(k); o[4] = uint(int(n)); o[5] = asuint(float(bit_cast<half>(k)));
    o[6] = asuint(float(bit_cast<half>(n)));
}""",
        [0, 0x3FE00000, 1, 0xC100, 0xC100 - 0x10000, *[0xC0200000 - (1 << 32)] * 2],
        ("vulkan", "slang"),
    ),
    "empty_structures": (
        """struct Empty { int f() { return 3; } }; struct H { Empty e; int x; };
RWStructuredBuffer<int> o; int use(Empty e, int k) { return k + e.f(); }
"""
        + MAIN
        + "{ Empty e; o[0] = use(e, 1); o[1] = use(Empty(), 4); H h; h.x = 3; h.e = e; o[2] = h.x + h.e.f(); }",
        [4, 7, 6],
        ("vulkan", "slang", "wgsl"),
    ),
    "constrained_extensions": (
        """struct Pair<T> { T a; T b; };
extension<T : __BuiltinIntegerType> Pair<T> { T both() { return a & b; } }
extension<T : __BuiltinFloatingPointType> Pair<T> { T middle() { return (a + b) / T(2); } }
RWStructuredBuffer<int> o;
"""
        + MAIN
        + "{ Pair<int> p = { 6, 3 }; Pair<float> q = { 6, 3 }; o[0] = p.both(); o[1] = int(q.middle() * 10); }",
        [2, 45],
        ("vulkan", "slang", "wgsl"),
    ),
    "select_of_two_types": (
        "RWStructuredBuffer<int> o;"
        + MAIN
        + "{ bool c = o[9] == 0; o[0] = int(select(c, 1, 2.5) * 2); o[1] = int(select(!c, 1, 2.5) * 2); }",
        [2, 5],
        ("vulkan", "slang", "wgsl"),
    ),
}


def _signed(value):
    return value - (1 << 32) if value >= 1 << 31 else value


@pytest.mark.parametrize(
    ("name", "target"),
    [(name, target) for name, program in PROGRAMS.items() for target in program[2]],
)
def test_programs_give_slangs_values(tmp_path, name, target):
    source, expected, _ = PROGRAMS[name]
    found = _results(tmp_path, target, source, ".slang", [[0] * 64])
    assert [_signed(value) for value in found[0][: len(expected)]] == expected


@pytest.mark.parametrize("target", ["opengl", "metal"])
def test_a_reference_argument_of_another_type_goes_through_a_variable(tmp_path, target):
    path = tmp_path / "program.slang"
    path.write_text(PROGRAMS["reference_arguments"][0])
    written = crosstl.translate(str(path), backend=target, format_output=False)
    assert "int next_v = int(c);" in written
    assert "c = uint(next_v);" in written
