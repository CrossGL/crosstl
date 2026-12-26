"""Structures named like a vector of a target's library, and what Mojo programs with atomics become."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

VECTORS = """
struct Vec3 { float x, y, z; };
struct Mat2 { Vec3 rows[2]; float w; };
__device__ Vec3 twice(Vec3 v) { return Vec3{v.x * 2.0f, v.y * 2.0f, v.z * 2.0f}; }
__global__ void f(Vec3* p, float* o) {
  int i = blockIdx.x;
  Mat2 m; m.rows[0] = p[i]; m.rows[1] = twice(p[i]); m.w = 1.0f;
  p[i] = m.rows[1];
  float3 w = make_float3(p[i].x, p[i].y, p[i].z);
  o[i] = dot(w, w) + m.rows[0].z + m.w;
}
"""
COUNTS = """
from gpu import global_idx
from memory import UnsafePointer
from os import Atomic
fn f(data: UnsafePointer[UInt32], bins: UnsafePointer[UInt32]):
    if data[Int(global_idx.x)] > 1:
        _ = Atomic.fetch_add(bins + Int(data[Int(global_idx.x)]), 1)
        Atomic.max(bins, data[Int(global_idx.x)])
"""


def _translated(tmp_path, source, target, name):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_a_structure_named_like_a_vector_keeps_its_layout(tmp_path, target):
    values = [("f", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), ("f", [0.0] * 2)]
    points, sums = kernel_values(tmp_path, VECTORS, target, values, 2, ".cu")
    assert points == [2.0, 4.0, 6.0, 8.0, 10.0, 12.0]
    assert sums == [60.0, 315.0]


def test_atomics_whose_values_are_dropped_need_no_barriers(tmp_path):
    assert "Barrier" not in _translated(tmp_path, COUNTS, "cgl", "s.mojo")
    read = COUNTS.replace("_ = Atomic", "data[0] = Atomic")
    assert _translated(tmp_path, read, "cgl", "s.mojo").count("memoryBarrier()") == 4


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_threads_count_in_a_branch(tmp_path, target):
    values = [("I", [1, 2, 3, 3]), ("I", [0] * 4)]
    result = kernel_values(tmp_path, COUNTS, target, values, 4, ".mojo")
    assert result[1] == [3, 0, 1, 2]


def test_mojo_has_no_form_for_discarded_fragments(tmp_path):
    source = """shader S { fragment { vec4 main(float a) @gl_FragColor {
        if (a < 0.5) { discard; } return vec4(a); } } }"""
    with pytest.raises(Exception, match="discards fragments"):
        _translated(tmp_path, source, "mojo", "s.cgl")
