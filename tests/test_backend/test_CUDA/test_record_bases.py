"""CUDA structures with base structures: the values that C++ computes, and what has no form in CrossGL."""

import pytest

import crosstl
from tests.kernel_value_helpers import kernel_values
from tools.coverage import validators

DERIVED = """
struct A { float w; __device__ float big() const { return w * 100; } };
struct B { int y; int z = 4; __device__ B(int a) : y(a + 1) {} __device__ int twice() const { return y * 2; } };
struct V : public B { int x; __device__ V(int p, int q) : B(p * 2), x(q) {} __device__ int sum() const { return x + y; } };
struct W : V { __device__ W() : V(3, 4) {} __device__ int twice() const { return 7; } };
struct D : A { int n; };
__global__ void k(const int* input,int* output){ V v(input[0], 1); W w; D d = {{2.0f}, 3}; D e; e.w = 5; e.n = 1;
  output[0] = v.sum() + v.z; output[1] = v.twice() + w.twice() * 100 + w.sum() * 1000 + (int)d.big() * d.n + (int)e.big(); }
"""


@pytest.mark.parametrize("target", ["directx", "opengl", "vulkan", "wgsl", "rust"])
def test_a_derived_structure_has_the_members_of_its_bases(tmp_path, target):
    buffers = [("i", [3, 5, 7, 0]), ("i", [0, 0])]
    values = kernel_values(tmp_path, DERIVED, target, buffers, 1, suffix=".cu")
    assert values[1] == [12, 12814]


def translate(tmp_path, source, target):
    path = tmp_path / "program.cu"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["cuda", "hip", "opencl", "mojo", "metal", "slang"])
def test_the_translation_compiles(tmp_path, target):
    code = translate(tmp_path, DERIVED, target)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log


BASE = "struct B { int y; }; struct V : B { int x; };"
OWN = "struct B { int y; %s }; struct V : B { int x; %s };"


@pytest.mark.parametrize(
    "records, body, reason",
    [
        (BASE + "__device__ void f(B b) {}", "V v; f(v);", "as its base 'B'"),
        (BASE, "V v; B b = v; o[0] = b.y;", "as its base 'B'"),
        (
            BASE + "__device__ int f(const B* b) { return b->y; }",
            "V v; o[0] = f(&v);",
            "as its base 'B'",
        ),
        (
            "struct B { int x; }; struct V : B { int x; };",
            "V v; o[0] = v.x;",
            "one of its bases has too",
        ),
        (
            OWN % ("B(int a) : y(a) { y += 1; }", "V() : B(2), x(1) {}"),
            "V v; o[0] = v.y;",
            "has a body",
        ),
        (
            OWN % ("B(int a) : y(a * a) {}", "V(int p) : B(p + 1), x(1) {}"),
            "V v(2); o[0] = v.y;",
            "uses an argument twice",
        ),
        (
            OWN % ("", "V(int p) : B(p), x(1) {}"),
            "V v(2); o[0] = v.y;",
            "has no constructor",
        ),
    ],
)
def test_a_base_that_is_an_object_of_its_own_is_refused(
    tmp_path, records, body, reason
):
    source = f"{records}\n__global__ void k(int* o) {{ {body} }}"
    with pytest.raises(ValueError, match=reason):
        translate(tmp_path, source, "cgl")
