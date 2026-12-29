"""Static constant members of CUDA and HIP structures: constants of the program, and no part of an object."""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

PROGRAM = """
const int G = 2;
struct S { static constexpr int N = 4; float a; float b = 2.0f; };
struct T { static const int N = G * 3; static constexpr float W[2] = {1.5f, 2.5f}; float a[N]; float b;
  __device__ float total() const { float s = b; for (int i = 0; i < N; i++) s += a[i]; return s + W[1]; } };
struct D : S { static constexpr int M = N + 1; float c; __device__ int m() const { return M * 10 + N; } };
__global__ void k(float* o) { S s = {1.0f}; S q; q.a = 3.0f; T t = {{5.0f}, 7.0f}; float z[S::N]; z[3] = 2.0f; D d; d.a = 0; d.c = 1.0f;
 o[0] = s.a + s.b * S::N + q.b; o[1] = t.a[0] + t.b*T::N; o[2] = t.total() + t.W[0]; o[3] = z[3] + T::W[1]; o[4] = d.m() + D::N + D::M + d.M; o[5] = 7.0f; }
"""
SUFFIXES = ("cu", "hip")


def _translate(tmp_path, source, target, suffix="cu"):
    path = tmp_path / f"kernel.{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "directx"])
def test_static_members_have_the_values_of_cpp(tmp_path, target, suffix):
    buffers = [("f", [0.0] * 6)]
    written = kernel_values(tmp_path, PROGRAM, target, buffers, 1, suffix=f".{suffix}")
    # What clang++ -std=c++17 computes.
    assert written[0] == [11, 47, 16, 4.5, 68, 7]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
    "target", ["cuda", "hip", "opencl", "rust", "mojo", "slang", "metal"]
)
def test_static_members_translate(tmp_path, target, suffix):
    code = _translate(tmp_path, PROGRAM, target, suffix)
    if not validators.missing(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log + code


def test_a_local_name_hides_a_static_member(tmp_path):
    source = """
struct S { static constexpr int N = 4; float a;
  __device__ int own() const { return N; }
  __device__ int hidden(int N) const { return N; } };
__global__ void k(int* o) { S s; s.a = 0.0f; o[0] = s.own(); o[1] = s.hidden(9); }
"""
    glsl = " ".join(_translate(tmp_path, source, "opengl").split())
    assert "const int S_N = 4;" in glsl
    assert re.search(r"int S_own\(S this_\) \{ return S_N; \}", glsl), glsl
    assert re.search(r"int S_hidden\(S this_, int N\) \{ return N; \}", glsl), glsl


def test_a_member_array_sized_by_a_program_constant_has_a_number(tmp_path):
    source = """
const int N = 4;
struct T { float a[N]; };
__global__ void k(float* o) { T t; t.a[0] = 1.0f; o[0] = t.a[0]; }
"""
    for target in ("cuda", "hip", "opencl"):
        assert "float a[4];" in _translate(tmp_path, source, target)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("target", ["opengl", "vulkan", "wgsl", "directx"])
def test_specializations_read_their_own_static_members(tmp_path, target, suffix):
    source = """
template<int Rows, int Cols>
struct Tile {
    static constexpr int I = Rows, J = Cols;
    static constexpr int ne = I * J / 32;
    int x[ne];
};
template<int Rows, int Cols>
__device__ int get(const Tile<Rows, Cols> &t) {
    return t.I + t.J * 10 + t.ne * 100 + t.x[0];
}
__global__ void k(int *o) {
    Tile<16, 8> a;
    Tile<8, 8> b;
    a.x[0] = 2;
    b.x[0] = 4;
    o[0] = get(a);
    o[1] = get(b);
    o[2] = a.ne - b.ne;
}
"""
    buffers = [("i", [-1, -1, -1])]
    written = kernel_values(tmp_path, source, target, buffers, 1, suffix=f".{suffix}")
    assert written[0] == [498, 292, 2]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_shadowed_receivers_and_fields_keep_their_own_members(tmp_path, suffix):
    source = """
struct A { static constexpr int N = 3; int tag; };
struct B { static constexpr int N = 8; int tag; };
struct C : A { int N; };
__device__ int read(A t) {
    int v = t.N;
    if (t.tag == 1) {
        B t = {1};
        v = 10 * v + t.N;
    }
    return 10 * v + t.N;
}
__global__ void k(int *o) {
    A a = {1};
    C c;
    c.N = 7;
    o[0] = read(a);
    o[1] = c.N;
}
"""
    code = _translate(tmp_path, source, "cgl", suffix)
    assert "c.N = 7;" in code and "o[1] = c.N;" in code
    assert set(re.findall(r"(\w+)\.N\b", code)) == {"c"}
