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


def test_an_unconverted_argument_outranks_a_vector_made_from_it(tmp_path):
    overloads = """
        template <typename S> S offset(uint elem, constant const S* strides) { return elem * strides[0]; }
        template <typename S> S offset(S elem, constant const S* strides) { return elem * strides[1]; }
        template <typename S> S offset(uint3 elem, constant const S* strides) { return elem.x * strides[2]; }
        template <typename S> S offset(uint elem, device const S* strides) { return elem * strides[3]; }
        kernel void k(device float* out [[buffer(0)]], constant const size_t* strides [[buffer(1)]],
                      uint3 tid [[thread_position_in_grid]]) {
            out[offset(ARGUMENT, strides)] = 1.0f;
        }
        """
    scalar = translate(tmp_path, overloads.replace("ARGUMENT", "tid.z"))
    vector = translate(tmp_path, overloads.replace("ARGUMENT", "tid"))
    assert "strides[0]" in scalar and "strides[2]" not in scalar
    assert "strides[2]" in vector and "strides[0]" not in vector


def test_a_deduced_call_instantiates_static_members_of_its_template_argument(tmp_path):
    code = translate(
        tmp_path,
        """
        template <typename T> struct MaxOp { static inline T identity() { return T(-1000); } static inline T reduce(T a) { return simd_max(a); } };
        struct R { float v; uint i; };
        template <template <typename> class OpFn, typename TA, enable_if_t<is_floating_point_v<TA>, bool> = true>
        inline R arg(TA val, uint idx) {
          using Op = OpFn<TA>;
          const TA winner = Op::reduce(val);
          return {winner, simd_min(winner == val ? idx : 100u)};
        }
        template <template <typename> class OpFn, typename TA, enable_if_t<!is_floating_point_v<TA>, bool> = true>
        inline R arg(TA val, uint idx) {
          using Op = OpFn<TA>;
          const TA winner = Op::reduce(val);
          return {float(winner), idx};
        }
        template <template <typename> class OpFn, typename T>
        kernel void k(device const T* in [[buffer(0)]], device T* o [[buffer(1)]], uint i [[thread_position_in_grid]]) {
          using Op = OpFn<T>;
          T best = Op::identity();
          R r = arg<OpFn>(best + in[i], i);
          o[r.i] = T(r.v);
        }
        template [[host_name("kmax")]] kernel void k<MaxOp, float>(device const float*, device float*, uint);
        """,
    )
    assert "float winner = MaxOp_float__reduce(val);" in code
    assert "float best = MaxOp_float__identity();" in code
    assert "return simd_max(a);" in code


def test_a_member_template_calls_a_functor_after_its_structure_waited_for_a_deduced_call(
    tmp_path,
):
    code = translate(
        tmp_path,
        """
        struct MaxOp { template <typename T> static constexpr T apply(T x, T y) { return max(x, y); } };
        template <typename T, int R, int C> struct Frag {
          static constant constexpr const int kC = C;
          typedef vec<T, C> frag_type;
          template <typename Op> static constexpr void row_reduce(thread const frag_type& v, thread T* r) {
            T t = Op::apply(v.x, v.y);
            t = Op::apply(t, simd_shuffle_xor(t, ushort(1)));
            r[0] = Op::apply(r[0], t);
          }
        };
        template <typename T, int R, int C, typename F = Frag<T, 1, 2>> struct Tile {
          using frag_type = typename F::frag_type;
          frag_type val[R * C];
          thread frag_type& at(short i, short j) { return val[i * C + j]; }
          thread const frag_type& at(short i, short j) const { return val[i * C + j]; }
          template <typename Op> void row_reduce(thread T vals[R]) const thread {
            for (short i = 0; i < R; ++i) for (short j = 0; j < C; ++j) F::template row_reduce<Op>(at(i, j), &vals[i]);
          }
        };
        template <typename T, int R, int C, typename F> void twice(thread Tile<T, R, C, F>& t) { t.at(0, 0) *= T(2); }
        template <typename T>
        kernel void k(device T* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {
          Tile<T, 1, 2> tile;
          tile.at(0, 0) = vec<T, 2>(o[i], o[i + 1]); tile.at(0, 1) = vec<T, 2>(o[i + 2], o[i + 3]);
          twice(tile);
          T m[1] = {0};
          tile.template row_reduce<MaxOp>(m);
          o[i] = m[0];
        }
        template [[host_name("kf")]] kernel void k<float>(device float*, uint);
        """,
    )
    assert "float t = MaxOp__apply__float(v.x, v.y);" in code
    assert "Tile_float_1_2__row_reduce__MaxOp(tile, m);" in code
