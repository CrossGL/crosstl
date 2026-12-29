"""``sizeof``, ``alignof`` and ``offsetof`` in CUDA and HIP, and structures whose layout an attribute changes.

The expected values are those that clang++ computes for the same source with the alignments of ``vector_types.h``.
"""

import struct

import pytest

import crosstl
from crosstl.backend.CUDA.buffer_layout_import import KernelBufferLayoutError
from tests.kernel_value_helpers import kernel_values

LANGUAGES = (".cu", ".hip")

PROGRAM = """
struct P { char t; double d; int n; };
struct Q { float3 p; float4 q; };
struct alignas(16) A { int value; };
struct __attribute__((packed)) K { char c; int i; double d; };
struct M { short s[3]; P p; float* ptr; char last; };
union U { int a; double b; float c[4]; };
struct W { float a; float b; }; struct X : W { int c; };
enum E { E0, E1 }; typedef Q Alias;
struct Z { float2 a; char3 b; uchar4 c; E e; Alias q[2]; bool f; };
struct G { struct I { short a; int b; }; I i[3]; char c; };
template <typename T, int N> struct V { T v[N]; char tag; };
template <typename T> __device__ int size_of(T x) { return sizeof(T) + sizeof(x); }
#pragma pack(push, 2)
struct R { char a; int b; };
#pragma pack(pop)
__global__ void k(float* o) {
  P p[4]; Q q; M m; P* pp = p;
  o[0] = sizeof(P); o[1] = sizeof(Q); o[2] = sizeof(float3) + alignof(Q); o[3] = sizeof(p) / sizeof(p[0]);
  o[4] = sizeof(A) + alignof(A); o[5] = sizeof(K); o[6] = sizeof(M) + sizeof(m.p) * 1000; o[7] = sizeof(U) + sizeof(X) * 100;
  o[8] = sizeof(Z) + alignof(Z) * 1000; o[9] = sizeof(G) + sizeof(G::I) * 100; o[10] = sizeof(V<double, 3>) + sizeof(V<char, 3>) * 100;
  o[11] = size_of(q) + sizeof(*pp) * 1000; o[12] = offsetof(M, p) + offsetof(Z, q) * 100; o[13] = sizeof(R) + sizeof(P*) * 10;
}
"""


def crossgl(tmp_path, source, suffix, target="cgl"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("suffix", LANGUAGES)
@pytest.mark.parametrize("target", ("opengl", "vulkan", "directx"))
def test_sizes_equal_cpp(tmp_path, target, suffix):
    values = kernel_values(
        tmp_path, PROGRAM, target, [("f", [0.0] * 14)], 1, suffix=suffix
    )
    assert list(values[0]) == [
        *(24, 32, 28, 4, 32, 13, 24048),
        *(1216, 16112, 828, 432, 24064, 3208, 86),
    ]


@pytest.mark.parametrize("suffix", LANGUAGES)
@pytest.mark.parametrize(
    "record",
    (
        "struct S { int a; virtual int get() { return a; } };",
        "struct B { double d; char c; }; struct S : B { char e; };",
        "struct alignas(alignof(double)) S { int a; };",
    ),
    ids=("virtual", "base-padding", "alignment-expression"),
)
def test_an_unknown_layout_is_refused(tmp_path, record, suffix):
    source = record + " __global__ void k(int* o) { o[0] = sizeof(S); }"
    with pytest.raises(Exception, match="(?i)sizeof|unsupported|cannot"):
        crossgl(tmp_path, source, suffix, "opengl")


@pytest.mark.parametrize(
    "record",
    (
        "struct S { char t; alignas(8) float f; };",
        "#pragma pack(push, 1)\nstruct S { char t; float f; };\n#pragma pack(pop)\n",
        "struct __attribute__((packed)) S { char t; float f; };",
        "struct S { char t; float f; } __attribute__((packed));",
        "typedef struct { char t; float f; } __attribute__((packed)) S;",
        "struct S { char t; float f; virtual int g(); };",
        "struct B { virtual int g(); char t; }; struct S : B { float f; };",
    ),
)
def test_a_buffer_of_a_structure_with_another_layout_is_refused(tmp_path, record):
    source = record + " __global__ void k(const S* s, float* o) { o[0] = s[1].f; }"
    with pytest.raises(KernelBufferLayoutError):
        crossgl(tmp_path, source, ".cu")


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_a_structure_with_bit_fields_has_the_layout_of_its_words(tmp_path, suffix):
    source = (
        "struct S { int t : 3; int u : 5; float f; };"
        "__global__ void k(float* o, const S* s) { o[0] = s[1].f; o[1] = s[1].u; o[2] = sizeof(S); }"
    )
    words = [0, 0.0, (-4 & 31) << 3 | 2, 7.5]
    data = struct.unpack("4f", struct.pack("IfIf", *words))
    values = kernel_values(
        tmp_path, source, "opengl", [("f", [0.0] * 3), ("f", data)], 1, suffix=suffix
    )
    assert list(values[0]) == [7.5, -4, 8]


def test_a_pack_pragma_ends_with_its_pop(tmp_path):
    source = """
#pragma pack(push, 1)
struct P { char t; float f; };
#pragma pack(pop)
struct S { int t; float f; };
__global__ void k(const S* s, float* o) { P p; p.f = s[1].f; o[0] = p.f; }
"""
    assert "P p;" in crossgl(tmp_path, source, ".cu", "opengl")


@pytest.mark.parametrize("suffix", LANGUAGES)
def test_a_member_function_is_called_on_the_result_of_another(tmp_path, suffix):
    source = """
    struct N { int d; __device__ int twice() const { return d * 2; } };
    struct T { N n[2]; __device__ N pick(int i) const { return n[i]; } };
    __global__ void k(int* o) { T t; t.n[1].d = 4; o[0] = t.pick(1).twice(); }
    """
    values = kernel_values(tmp_path, source, "opengl", [("i", [0])], 1, suffix=suffix)
    assert list(values[0]) == [8]


@pytest.mark.parametrize("target", ("opengl", "vulkan", "directx"))
def test_cuda_bfloat_aliases_have_the_sdk_size_and_alignment(tmp_path, target):
    source = """
#include <cuda_bf16.h>
template <typename T> __device__ int bytes() { return sizeof(T); }
__global__ void k(int *o) {
  o[0] = sizeof(nv_bfloat16);
  o[1] = sizeof(nv_bfloat162);
  o[2] = alignof(nv_bfloat16);
  o[3] = alignof(nv_bfloat162);
  o[4] = bytes<nv_bfloat16>();
  o[5] = bytes<nv_bfloat162>();
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [-1] * 7)], 1, suffix=".cu")
    assert list(values[0]) == [2, 4, 2, 4, 2, 4, -1]


@pytest.mark.parametrize(
    "declaration",
    ("using nv_bfloat16 = double;", "long long nv_bfloat16;", "int nv_bfloat16[2];"),
)
def test_a_local_name_hides_the_cuda_bfloat_alias(tmp_path, declaration):
    source = f"""
#include <cuda_bf16.h>
__global__ void k(int *o) {{
  {declaration}
  o[0] = sizeof(nv_bfloat16);
}}
"""
    metal = crossgl(tmp_path, source, ".cu", "metal")
    assert "o[0] = 8;" in metal


def test_without_the_cuda_header_the_alias_belongs_to_the_program(tmp_path):
    source = """
using nv_bfloat16 = unsigned int;
__global__ void k(int *o) { o[0] = sizeof(nv_bfloat16); }
"""
    assert "o[0] = 4;" in crossgl(tmp_path, source, ".cu", "metal")


@pytest.mark.parametrize(
    "declaration",
    ("using nv_bfloat16 = double;", "long long nv_bfloat16;", "int nv_bfloat16[2];"),
)
def test_sizeof_finds_a_cuda_alias_again_when_a_block_ends(tmp_path, declaration):
    source = f"""
#include <cuda_bf16.h>
__global__ void k(int *o) {{
  o[0] = sizeof(nv_bfloat16);
  {{
    {declaration}
    o[1] = sizeof(nv_bfloat16);
  }}
  o[2] = sizeof(nv_bfloat16);
}}
"""
    metal = crossgl(tmp_path, source, ".cu", "metal")
    for index, width in enumerate((2, 8, 2)):
        assert f"o[{index}] = {width};" in metal


@pytest.mark.parametrize("target", ("vulkan", "directx", "opengl"))
def test_nested_bfloat_alias_and_variable_sizes(tmp_path, target):
    source = """
#include <cuda_bf16.h>
__global__ void k(int *o) {
  o[0] = sizeof(nv_bfloat162);
  {
    using nv_bfloat162 = long long;
    o[1] = sizeof(nv_bfloat162);
    {
      int nv_bfloat162[3];
      o[2] = sizeof(nv_bfloat162);
    }
    o[3] = sizeof(nv_bfloat162);
  }
  o[4] = sizeof(nv_bfloat162);
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [-1] * 6)], 1, suffix=".cu")
    assert list(values[0]) == [4, 8, 12, 8, 4, -1]
