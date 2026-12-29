"""Uninstantiated kernel templates and their device function tables in CUDA and HIP headers."""

import pytest

import crosstl
from crosstl.backend.CUDA.reference_parameters import ReferenceParameterError
from tests.kernel_value_helpers import kernel_values

HEADER = """
static __device__ int step(int& x, int& y) {
    x += 5;
    y += 2;
    return x - y;
}
static __device__ int combine(int* p) { return step(p[0], p[1]); }
typedef int (*Op)(int*);
template<int N, int Tag> struct Dispatch {};
template<int N> struct Dispatch<N, 1> {
    static constexpr Op run = combine;
};
template<int N> static __global__ void staged(int* data) {
    data[N] = Dispatch<N, 1>::run(data);
}
"""
KERNEL = """
__global__ void eval(int* data) {
    data[0] = data[0] * 3 + 4;
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_an_unused_header_does_not_make_an_entry_point(tmp_path, suffix):
    source = tmp_path / f"unit{suffix}"
    source.write_text(HEADER + KERNEL)
    code = crosstl.translate(str(source), backend="cgl", format_output=False)
    assert "eval(" in code
    for name in ("staged", "Dispatch", "combine", "step"):
        assert name not in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "wgsl"])
def test_the_concrete_kernel_runs_without_the_function_table(tmp_path, suffix, target):
    values = kernel_values(
        tmp_path, HEADER + KERNEL, target, [("i", [7, 11, 13])], 1, suffix=suffix
    )
    assert list(values[0]) == [25, 11, 13]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "source",
    [
        HEADER,
        HEADER.replace("static __global__", "__global__") + KERNEL,
        HEADER + KERNEL + "void start(int* p) { staged<2><<<1, 1>>>(p); }",
        HEADER
        + KERNEL
        + "void start(int* p) { auto ptr = &staged<2>; eval<<<1, 1>>>(p); }",
        HEADER + KERNEL + """
        void register_kernel(void (*p)(int*));
        inline void setup() { register_kernel(&staged<2>); }
        void start(int* p) { setup(); eval<<<1, 1>>>(p); }
        """,
        HEADER + KERNEL + "template __global__ void staged<2>(int*);",
        HEADER + KERNEL.replace("data[0] * 3 + 4", "Dispatch<2, 1>::run(data)"),
    ],
)
def test_a_retained_template_still_rejects_shared_writes(tmp_path, suffix, source):
    path = tmp_path / f"unit{suffix}"
    path.write_text(source)
    with pytest.raises(ReferenceParameterError, match="argument 1 of 'step'"):
        crosstl.translate(str(path), backend="cgl", format_output=False)
