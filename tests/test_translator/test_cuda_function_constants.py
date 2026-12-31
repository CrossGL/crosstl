"""Constant function pointers used by CUDA and HIP trait-selected device kernels."""

import pytest

import crosstl
from crosstl.backend.common_ast import FunctionCallNode, VariableNode
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.CudaParser import CudaParser
from crosstl.backend.CUDA.record_types import walk
from crosstl.backend.CUDA.template_instances import instantiate_templates
from crosstl.backend.HIP.HipLexer import HipLexer
from crosstl.backend.HIP.HipParser import HipParser
from tests.kernel_value_helpers import kernel_values

HEADER = """
typedef int (*Op)(int);
template<int B> static __device__ int add(int n) { return n + B; }
"""

SOURCE = HEADER + """
template<int D> struct Ops {
    static constexpr Op apply = add<D>;
};
template<int N> static __device__ int run(int n) {
    constexpr Op step = Ops<N>::apply;
    if (n < 0) return step(n);
    return step(step(n));
}
__global__ void eval(int* out) {
    constexpr Op adjust = add<7>;
    int add_7 = 4;
    out[0] = adjust(add_7);
    out[1] = run<7>(4);
    out[2] = run<9>(-12);
    out[3] = run<9>(5);
}
"""


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_one_instance_per_address_and_no_dispatch_table(tmp_path, suffix):
    path = tmp_path / f"callbacks{suffix}"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert code.count("i32 add_7_(") == code.count("i32 add_9(") == 1
    assert "Ops_" not in code and "step(" not in code and "adjust" not in code


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["opengl", "vulkan", "directx", "wgsl"])
def test_values_through_local_and_trait_selected_pointers(tmp_path, suffix, target):
    result = kernel_values(tmp_path, SOURCE, target, [("i", [0] * 4)], 1, suffix=suffix)
    assert list(result[0]) == [11, 18, -3, 23]


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_number_in_a_block_hides_a_constant(tmp_path, suffix):
    source = HEADER + """
__global__ void eval(int* out) {
    constexpr Op invoke = add<5>;
    if (out[0] == 0) {
        int invoke = 3;
        out[1] = invoke;
    }
    out[0] = invoke(2);
}
"""
    result = kernel_values(
        tmp_path, source, "vulkan", [("i", [0, 0])], 1, suffix=suffix
    )
    assert list(result[0]) == [7, 3]


@pytest.mark.parametrize(
    "lexer, parser", [(CudaLexer, CudaParser), (HipLexer, HipParser)]
)
@pytest.mark.parametrize(
    "code",
    [
        "Op invoke = add<5>;",
        "constexpr Op invoke = add<5>; Op copy = invoke;",
        "constexpr Op invoke = add<5>; if (n) { constexpr Op invoke = add<9>; out[1] = invoke(0); }",
        "constexpr Op invoke = other<5>;",
    ],
)
def test_only_calls_of_a_single_unambiguous_constant_are_changed(lexer, parser, code):
    source = (
        HEADER
        + "__global__ void eval(int* out, int n) { "
        + code
        + " out[0] = invoke(n); }"
    )
    program = parser(lexer(source).tokenize()).parse()
    instantiate_templates(program)
    assert any(
        isinstance(node, VariableNode) and node.name == "invoke"
        for node in walk(program)
    )
    assert any(
        isinstance(node, FunctionCallNode) and node.name == "invoke"
        for node in walk(program)
    )


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_class_initializers_do_not_capture_the_callers_locals(tmp_path, suffix):
    source = HEADER + """
    constexpr int scale = 3;
    template<int D> struct Ops {
        static constexpr int bias = D + 2;
        static constexpr Op apply = add<scale>;
        static constexpr Op second = add<bias>;
    };
    __global__ void eval(int* out) {
        constexpr int scale = 7;
        constexpr int bias = 17;
        constexpr Op first = Ops<7>::apply;
        constexpr Op next = Ops<7>::second;
        constexpr Op local = add<bias>;
        out[0] = first(4);
        out[1] = next(4);
        out[2] = local(4);
    }
    """
    result = kernel_values(
        tmp_path, source, "vulkan", [("i", [0] * 3)], 1, suffix=suffix
    )
    assert list(result[0]) == [7, 13, 21]


@pytest.mark.parametrize(
    "lexer, parser", [(CudaLexer, CudaParser), (HipLexer, HipParser)]
)
def test_overload_selection_is_not_inferred_from_the_later_call(lexer, parser):
    source = HEADER + """
    template<int N> static __device__ float add(float n) { return n - N; }
    __global__ void eval(int* out) {
        constexpr Op invoke = add<5>;
        out[0] = invoke(0.5f);
    }
    """
    program = parser(lexer(source).tokenize()).parse()
    instantiate_templates(program)
    assert any(
        isinstance(node, FunctionCallNode) and node.name == "invoke"
        for node in walk(program)
    )
