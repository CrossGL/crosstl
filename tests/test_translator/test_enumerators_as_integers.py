"""Enumerators where a program needs an integer: C converts them without a word, Rust only in a cast."""

import pytest

from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

SOURCE = """
shader S {
    enum Mode { SLOW, FAST = 2 }
    struct Pair { int a; uint b; };
    RWStructuredBuffer<uint> o @binding(0);
    int fast(int a) { return Mode::FAST; }
    compute { @numthreads(1, 1, 1) void main() {
        const int k = Mode::FAST; o[0] = uint(k);
        int j; j = Mode::FAST; o[1] = uint(j + Mode::SLOW);
        o[2] = Mode::FAST; o[3] = uint(fast(1));
        Pair p; p.a = Mode::FAST; Pair q = Pair(Mode::FAST, 1u); o[4] = uint(p.a + q.a);
        int list[2] = {Mode::FAST, Mode::SLOW}; o[5] = uint(list[0]);
    } }
}
"""
UPDATES = """
shader S {
    RWStructuredBuffer<float> o @binding(0);
    compute { @numthreads(1, 1, 1) void main() {
        mat3 m = mat3(1, 2, 3, 4, 5, 6, 7, 8, 9); int k = int(o[0]);
        m[k].xy++; m[k].zx--; o[0] = m[1].x; o[1] = m[1].y; o[2] = m[1].z;
        vec3 v = vec3(1.0); v.xz++; ++v.xy; o[3] = v.x * 100.0 + v.y * 10.0 + v.z;
    } }
}
"""


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_enumerators_convert_to_integers(tmp_path, target):
    values = kernel_values(tmp_path, SOURCE, target, [("I", [9] * 6)], 1, ".cgl")
    assert values == [[2, 2, 2, 2, 4, 2]]


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_increments_of_several_components(tmp_path, target):
    values = kernel_values(tmp_path, UPDATES, target, [("f", [1.0] * 4)], 1, ".cgl")
    assert values == [[4.0, 6.0, 5.0, 322.0]]
