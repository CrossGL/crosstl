"""Function templates that take a function, a value or a selected type as an argument, as llama.cpp and PyTorch do."""

import re

import pytest

import crosstl

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
TARGETS = ["metal", "directx", "opengl", "vulkan", "wgsl"]


def translate(tmp_path, source, target="metal"):
    shader = tmp_path / "kernels.metal"
    shader.write_text(HEADER + source)
    code = crosstl.translate(str(shader), target, format_output=False)
    return re.sub(r"\s+", " ", code)


ROWS = """
struct Args { uint n; };
typedef void (row_t)(Args args, device const float* in, device float* out, uint i);
typedef void (shared_row_t)(Args args, device const float* in, device float* out, threadgroup float* shared, uint i);
template <int N>
void plain(Args args, device const float* in, device float* out, uint i) { out[i] = in[i] * N + args.n; }
template <int N>
void grouped(Args args, device const float* in, device float* out, threadgroup float* shared, uint i) {
    shared[0] = in[i];
    out[i] = shared[0] * N + args.n;
}
template <row_t row>
void run(Args args, device const float* in, device float* out, threadgroup float* shared, uint i) {
    row(args, in, out, i);
}
template <shared_row_t row>
void run(Args args, device const float* in, device float* out, threadgroup float* shared, uint i) {
    row(args, in, out, shared, i);
}
typedef decltype(run<plain<1>>) run_t;
template <run_t f>
kernel void k(constant Args& args [[buffer(0)]], device const float* in [[buffer(1)]],
              device float* out [[buffer(2)]], threadgroup float* shared [[threadgroup(0)]],
              uint i [[thread_position_in_grid]]) {
    Args local = args;
    f(local, in, out, shared, i);
}
typedef decltype(k<run<plain<1>>>) kernel_t;
template [[host_name("k_plain")]] kernel kernel_t k<run<plain<2>>>;
template [[host_name("k_shared")]] kernel kernel_t k<run<grouped<3>>>;
"""


def test_the_type_of_a_function_argument_chooses_the_overload(tmp_path):
    code = translate(tmp_path, ROWS)
    plain = re.search(r"void run_plain_2\([^{]*\{([^}]*)\}", code).group(1)
    shared = re.search(r"void run_grouped_3\([^{]*\{([^}]*)\}", code).group(1)
    assert plain.strip() == "plain_2(args, in_, out_, i);"
    assert shared.strip() == "grouped_3(args, in_, out_, shared, i);"


VALUES = """
template <typename T, int N> T scale(T x) { return x * T(N); }
template <typename T> T twice(T x) { return CALL; }
template <typename T> T four(T x) { return twice<T>(x) + twice(x); }
kernel void k(device float* a [[buffer(0)]], device int* b [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    a[i] = four(a[i]);
    b[i] = four(b[i]);
}
"""


@pytest.mark.parametrize("target", TARGETS)
def test_a_generic_function_calls_a_template_with_a_value(tmp_path, target):
    code = translate(tmp_path, VALUES.replace("CALL", "scale<T, 2>(x)"), target)
    if target == "vulkan":
        assert code.count("OpFunctionCall") == 8
    else:
        assert "scale_float_2" in code
        assert "scale_int_2" in code


def test_a_generic_function_calls_a_template_whose_type_is_deduced(tmp_path):
    source = VALUES.replace("<typename T, int N>", "<int N, typename T>")
    code = translate(tmp_path, source.replace("CALL", "scale<2>(x)"))
    assert "float twice_float(float x) { return scale_2_float(x); }" in code
    assert "int twice_int(int x) { return scale_2_int(x); }" in code


@pytest.mark.parametrize(
    "declaration",
    [
        "struct Args { uint n; };",
        "typedef struct { uint n; } Args;",
        "typedef struct Tag { uint n; } Args;",
    ],
)
def test_a_structure_that_a_typedef_names_is_deduced(tmp_path, declaration):
    code = translate(
        tmp_path,
        declaration + """
        template <typename T, int N, typename A> void put(A args, device T* out, uint i) { out[i] = T(args.n * N); }
        template <typename T, typename A> void both(A args, device T* out, uint i) {
            put<T, 2, A>(args, out, i);
            out[i] += T(args.n);
        }
        kernel void k(constant Args& args [[buffer(0)]], device half* out [[buffer(1)]],
                      uint i [[thread_position_in_grid]]) {
            Args local = args;
            both<half>(local, out, i);
        }
        """,
    )
    assert "put_half_2_Args(args, out_, i);" in code
    assert "both_half_Args(local, out_, i);" in code


@pytest.mark.parametrize(
    "condition, arguments",
    [
        ("MODE == LOAD_NONZERO", ("LOAD_IDENTITY", "LOAD_NONZERO")),
        ("int(MODE) == 2", ("LOAD_IDENTITY", "LOAD_NONZERO")),
    ],
)
def test_an_enumerator_selects_the_type_of_a_member_alias(
    tmp_path, condition, arguments
):
    kernels = "".join(
        f'template [[host_name("k{index}")]] kernel void k<Sum<half, {argument}>>(device float*, uint);\n'
        for index, argument in enumerate(arguments)
    )
    code = translate(
        tmp_path,
        """
        enum LoadMode { LOAD_IDENTITY, LOAD_ABS, LOAD_NONZERO };
        template <typename T, enable_if_t<!is_same_v<T, long>, bool> = true> T total(T v) { return simd_sum(v); }
        template <typename T, enable_if_t<is_same_v<T, long>, bool> = true> T total(T v) { return v; }
        template <typename T> struct Wider { using type = T; };
        template <> struct Wider<half> { using type = float; };
        template <typename T> using wider_t = typename Wider<T>::type;
        template <typename T, LoadMode MODE> struct Sum {
            using acc_t = metal::conditional_t<CONDITION, uint, wider_t<T>>;
            static inline acc_t reduce(acc_t v) { return total(v); }
        };
        template <typename Op> kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            using acc_t = typename Op::acc_t;
            acc_t v = out[i];
            out[i] = Op::reduce(v);
        }
        """.replace("CONDITION", condition) + kernels,
    )
    assert "total_float(v)" in code
    assert "total_uint(v)" in code


FUNCTORS = """
template <typename T> struct Max {
    static inline T identity() { return T(-1000); }
    static inline T combine(T a, T b) { return max(a, b); }
};
template <typename T> struct Min {
    static inline T identity() { return T(1000); }
    static inline T combine(T a, T b) { return min(a, b); }
};
template <template <typename> class Op, typename T>
struct Reduce {
    using acc_t = T;
    static inline acc_t identity() { return Op<acc_t>::identity(); }
    static inline acc_t combine(acc_t a, acc_t b) { return Op<acc_t>::combine(a, b); }
};
template <typename OP, typename T>
kernel void k(device const T* in [[buffer(0)]], device T* out [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    typename OP::acc_t v = OP::identity();
    for (uint j = 0; j < 4; j++) v = OP::combine(v, in[i * 4 + j]);
    out[i] = v;
}
template [[host_name("largest")]] kernel void k<Reduce<Max, float>, float>(device const float*, device float*, uint);
template [[host_name("smallest")]] kernel void k<Reduce<Min, int>, int>(device const int*, device int*, uint);
"""


@pytest.mark.parametrize("target", ["metal", "directx", "vulkan", "wgsl"])
@pytest.mark.parametrize("keyword", ["class", "typename"])
def test_a_template_as_a_template_argument(tmp_path, target, keyword):
    source = FUNCTORS.replace("class Op", f"{keyword} Op")
    code = translate(tmp_path, source, target)
    if target == "metal":
        assert "return Max_float__combine(a, b);" in code
        assert "return Min_int__combine(a, b);" in code
        assert "return max(a, b);" in code
        assert "return int(1000);" in code


def test_a_template_as_an_argument_of_a_function_template(tmp_path):
    code = translate(
        tmp_path,
        """
        template <typename T> struct Twice { T operator()(T x) { return x + x; } };
        template <typename T> struct Square { T operator()(T x) { return x * x; } };
        template <template <typename> class Op, typename T> T apply(T x) { Op<T> op; return op(x); }
        kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
            out[i] = apply<Twice>(out[i]) + apply<Square, float>(out[i]);
        }
        """,
    )
    assert "return x + x;" in code
    assert "return x * x;" in code
