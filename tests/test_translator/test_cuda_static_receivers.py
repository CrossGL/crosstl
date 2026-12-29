"""Static CUDA and HIP calls through objects evaluate the receiver and use its type."""

import pytest

import crosstl
from crosstl.backend.HIP.HipCrossGLCodeGen import HipRecordSemanticError
from crosstl.backend.import_refusals import CudaImportRefused
from tests.kernel_value_helpers import kernel_values


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_select_the_method_of_each_template_specialization(tmp_path, suffix, target):
    source = """
template<int M, int N> struct Tile {
    int unused;
    static __device__ int get_i(int x) { return M + x; }
    static __device__ int get_j(int x) { return N - x; }
};
template<int M, int N> static __device__ int load_generic(const Tile<M, N>& t, int x) {
    return t.get_i(x) * 100 + t.get_j(x);
}
struct Other {
    int base;
    __device__ int get_i(int x) const { return base * x; }
};
__global__ void eval(int* out) {
    Tile<8,4> a;
    Tile<16,8> b;
    Other o; o.base = 11;
    out[0] = load_generic(a, 2);
    out[1] = load_generic(b, 3);
    out[2] = a.get_i(7) + b.get_i(8);
    out[3] = o.get_i(9);
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [0] * 4)], 1, suffix=suffix)
    assert list(values[0]) == [1002, 1905, 39, 99]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_discard_the_array_element_but_keep_the_increment(tmp_path, suffix, target):
    source = """
struct A { int pad; static __device__ int count(int a) { return a + 1; } };
__global__ void eval(int* out) {
    A values[2];
    int i = 0;
    out[0] = values[i++].count(1);
    out[1] = i;
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [0] * 2)], 1, suffix=suffix)
    assert list(values[0]) == [2, 1]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_resolve_mixed_methods_by_receiver_and_arity(tmp_path, suffix, target):
    source = """
struct Sample {
    int x;
    static __device__ int value(int a) { return a + 10; }
    __device__ int value(int a, int b) const { return x + a + b; }
};
struct Other {
    int pad;
    static __device__ int value(int a) { return a + 20; }
};
__global__ void eval(int* out) {
    Sample item; item.x = 3;
    Other spare;
    out[0] = item.value(2);
    out[1] = item.value(2, 7);
    out[2] = spare.value(3);
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [0] * 3)], 1, suffix=suffix)
    assert list(values[0]) == [12, 12, 23]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_evaluate_a_function_receiver_before_the_arguments(tmp_path, suffix, target):
    source = """
struct A {
    int pad;
    static __device__ int twice(int n) { return n*2; }
};
static __device__ A make(int &x) {
    A a;
    a.pad = ++x;
    return a;
}
__global__ void eval(int* out) {
    int i = 5;
    out[0] = make(i).twice(i);
    out[1] = i;
}
"""
    values = kernel_values(tmp_path, source, target, [("i", [0] * 2)], 1, suffix=suffix)
    assert list(values[0]) == [12, 6]


@pytest.mark.parametrize(
    ("suffix", "error"),
    [(".cu", CudaImportRefused), (".hip", HipRecordSemanticError)],
)
def test_equal_arity_does_not_silently_choose_the_instance_method(
    tmp_path, suffix, error
):
    source = """
struct S {
    int x;
    static __device__ int value(int a) { return a + 3; }
    __device__ int value(float b) const { return x; }
};
__global__ void eval(int* out) {
    S item; item.x = 99;
    out[0] = item.value(1);
}
"""
    path = tmp_path / f"overload{suffix}"
    path.write_text(source)
    with pytest.raises(error, match="value"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
