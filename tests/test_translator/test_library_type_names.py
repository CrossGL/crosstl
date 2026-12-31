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


NAMED_LIKE_TYPES = """
shader S {
    generic<T, N> struct Vec { T v[N]; };
    struct Int { uint i; float k; };
    struct Bool { uint i; float k; };
    struct Texture2d { uint i; float k; };
    struct Char { uint i; float k; };
    struct Short { uint i; float k; };
    RWStructuredBuffer<uint> o @binding(0);
    uint read(Texture2d t) { return t.i + uint(t.k); }
    compute { @numthreads(1, 1, 1) void main() {
        Vec<uint, 3> v; v.v[2] = o[0]; o[1] = v.v[2] + 1u;
        Int a = Int(o[0], 1.5); a.i += 2u; o[2] = a.i;
        Bool b = Bool(3u, 1.5); o[3] = b.i + uint(b.k * 2.0);
        Texture2d c = Texture2d(o[0], 4.0); o[4] = read(c);
        Char d = Char(o[0], 2.0); o[5] = d.i * uint(d.k);
        Short e = Short(o[0], 3.0); o[6] = e.i * uint(e.k);
    } }
}
"""


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_structures_named_like_other_types(tmp_path, target):
    """WGSL read ``Vec<uint, 3>`` as a vector and ``Int`` as an integer, SPIR-V ``Texture2d`` as a texture, HLSL and
    GLSL ``Char(a, b)`` as a conversion.
    """
    values = [("I", [5] + [0] * 7)]
    dx_layout = target == "directx"
    result = kernel_values(
        tmp_path, NAMED_LIKE_TYPES, target, values, 1, ".cgl", dx_layout=dx_layout
    )
    assert result == [[5, 6, 7, 6, 9, 10, 15, 0]]
