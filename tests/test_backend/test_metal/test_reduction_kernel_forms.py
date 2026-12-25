"""Forms of C++ that the reduction, softmax and normalization kernels of machine-learning libraries use."""

import re

import pytest

import crosstl
from crosstl.backend.Metal.preprocessor import MetalPreprocessor

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"


def translate(tmp_path, source, target="metal"):
    shader = tmp_path / "kernels.metal"
    shader.write_text(HEADER + source)
    code = crosstl.translate(str(shader), target, format_output=False)
    return re.sub(r"\s+", " ", code)


def kernel(body, parameters="", name="k"):
    return (
        f"kernel void {name}(device float* dst [[buffer(0)]]{parameters}, "
        f"uint t [[thread_position_in_grid]]) {{ {body} }}\n"
    )


PAIR = "struct Pair { float mean; float count; };\n"
ADD = (
    PAIR
    + "struct Add { Pair operator()(Pair a, Pair b) { return Pair{a.mean + b.mean, a.count + b.count}; } };\n"
)


@pytest.mark.parametrize(
    "call",
    [
        "this->operator()(a, Pair{b, 1.0f})",
        "(*this)(a, Pair{b, 1.0f})",
        "(*this).operator()(a, Pair{b, 1.0f})",
        "operator()(a, Pair{b, 1.0f})",
    ],
)
def test_member_functions_call_their_own_call_operator(tmp_path, call):
    code = translate(
        tmp_path,
        ADD
        + "struct Operation { Add op;\n"
        + "  Pair operator()(Pair a, Pair b) { return op(a, b); }\n"
        + f"  Pair operator()(Pair a, float b) {{ return {call}; }} }};\n"
        + kernel("Operation o; Pair a = o(Pair{dst[t], 0.0f}, 3.0f); dst[t] = a.mean;"),
    )
    assert "return Operation__operator_call(self, a, Pair{b, 1.0});" in code
    assert "return Add__operator_call(self.op, a, b);" in code


def test_call_operators_can_be_named(tmp_path):
    code = translate(
        tmp_path,
        ADD
        + kernel(
            "Add o; Pair a = o.operator()(Pair{dst[t], 0.0f}, Pair{1.0f, 2.0f}); dst[t] = a.mean;"
        ),
    )
    assert "Add__operator_call(o, Pair{dst[t], 0.0}, Pair{1.0, 2.0})" in code


def test_call_operator_of_a_specialization_prefers_the_exact_overload(tmp_path):
    """``MD<T>{...}`` in the member template is the type that the other overload's parameter has."""
    code = translate(
        tmp_path,
        "template <typename T> struct MD { uint c; T d; };\n"
        "struct Add { MD<float> operator()(MD<float> a, MD<float> b) { return MD<float>{a.c + b.c, a.d + b.d}; } };\n"
        "template <typename OP, typename T> struct operation { OP op; T operator()(T a, T b) { return op(a, b); } };\n"
        "template <typename OP, typename T> struct operation<OP, MD<T>> { OP op;\n"
        "  MD<T> operator()(MD<T> a, MD<T> b) { return op(a, b); }\n"
        "  template <typename U> MD<T> operator()(MD<T> a, U b) {\n"
        "    return this->operator()(a, MD<T>{ 0, static_cast<T>(b) }); } };\n"
        + kernel(
            "operation<Add, MD<float>> o; MD<float> a = MD<float>{t, 0}; a = o(a, h[t]); dst[t] = a.d;",
            ", device half* h [[buffer(1)]]",
        ),
    )
    assert (
        "operation_Add_MD_float__operator_call(self, a, MD_float{uint(0), float(b)})"
        in code
    )
    assert code.count("Add__operator_call(self.op, a, b)") == 1


@pytest.mark.parametrize("template", ["", "template <typename O> "])
def test_functors_are_called_through_pointers(tmp_path, template):
    functor = "O" if template else "Scale"
    code = translate(
        tmp_path,
        "struct Scale { float k; float operator()(float a) const { return a * k; }\n"
        "  float twice(float a) const { return 2.0f * a * k; } };\n"
        f"{template}float run(thread const {functor}* p, float a) {{ return (*p)(a) + p->twice(a) + p->operator()(a); }}\n"
        + kernel("Scale s; s.k = 2.0f; dst[t] = run(&s, dst[t]);"),
    )
    assert (
        "return Scale__operator_call(p[0], a) + Scale__twice(p[0], a) + Scale__operator_call(p[0], a);"
        in code
    )


def test_result_type_of_a_call_may_be_an_alias_of_a_structure(tmp_path):
    code = translate(
        tmp_path,
        "struct complex64_t { float real; float imag; };\ntypedef complex64_t cplx;\n"
        "template <typename U, typename T> inline U cast_to(T val) { return static_cast<U>(val); }\n"
        "struct Min { template <typename T> T operator()(T a, T b) { return a.real < b.real ? a : b; } };\n"
        + kernel(
            "Min op; cplx total = {0.0f, 0.0f}; total = op(cast_to<cplx>(in[t]), total); dst[t] = total.real;",
            ", device const cplx* in [[buffer(1)]]",
        ),
    )
    assert re.search(
        r"Min__operator_call__\w+\(op, cast_to\w*\(in_\[t\]\), total\)", code
    )


@pytest.mark.parametrize("target", ["metal", "directx"])
def test_a_structure_built_from_itself_is_a_copy(tmp_path, target):
    code = translate(
        tmp_path,
        PAIR
        + "kernel void k(device Pair* p [[buffer(0)]], uint t [[thread_position_in_grid]]) {\n"
        "  Pair a = Pair(p[t]); Pair b = (Pair)a; Pair c = static_cast<Pair>(b); Pair d = Pair{c}; p[t + 1] = d; }\n",
        target,
    )
    for copy in ("Pair b = a;", "Pair c = b;", "Pair d = c;"):
        assert copy in code


def test_threadgroup_references_are_passed_on(tmp_path):
    code = translate(
        tmp_path,
        PAIR
        + "void finish(device float* dst, threadgroup Pair &total, uint t) { dst[t] -= total.mean; }\n"
        "void run(device float* dst, threadgroup Pair &total, uint t) {\n"
        "  if (t == 0) total.mean = 2.0f; threadgroup_barrier(mem_flags::mem_threadgroup); finish(dst, total, t); }\n"
        + kernel("threadgroup Pair total; run(dst, total, t);"),
    )
    assert "void finish(device float* dst, threadgroup Pair& total, uint t)" in code
    assert "finish(dst, total, t);" in code


def test_members_of_threadgroup_references_type_functor_arguments(tmp_path):
    code = translate(
        tmp_path,
        PAIR
        + "struct Divide { template <typename T> T operator()(T a, T b) { return a / b; } };\n"
        "struct Finish { Divide divide;\n"
        "  void operator()(device float *dst, threadgroup Pair &total, constant float &p, uint t) {\n"
        "    dst[t] = divide(1.0f, total.count) + divide(p, 2.0f); } };\n"
        + kernel(
            "threadgroup Pair total; total.count = 1.0f; Finish f; f(dst, total, p, t);",
            ", constant float &p [[buffer(1)]]",
        ),
    )
    assert "Divide__operator_call__float(self.divide, 1.0, total.count)" in code


def test_program_scope_constants_are_template_arguments(tmp_path):
    code = translate(
        tmp_path,
        "constant uint MAX_SHARED = 32767;\n"
        "template <uint X, uint Y> constexpr uint div_ceil() { return X / Y + (X % Y > 0); }\n"
        "template <typename T> uint capacity(uint n) { return min(n, div_ceil<MAX_SHARED, sizeof(T)>()); }\n"
        "kernel void k(device uint* dst [[buffer(0)]], uint t [[thread_position_in_grid]]) { dst[t] = capacity<half>(t); }\n",
    )
    assert "return min(n, div_ceil_MAX_SHARED_sizeof_half());" in code
    assert "return MAX_SHARED / 2" in code


def test_defaulted_constructors_leave_an_aggregate(tmp_path):
    code = translate(
        tmp_path,
        "template <typename T> struct MD { T m; float d; constexpr MD<T>() = default;\n"
        "  constexpr MD<T>() threadgroup = default; };\n"
        + kernel("MD<float> a = MD<float>{dst[t], 0.0f}; dst[t] = a.m + a.d;"),
    )
    assert "MD_float a = MD_float{dst[t], 0.0};" in code


def test_locals_may_hide_the_function_template_around_them(tmp_path):
    code = translate(
        tmp_path,
        "template <typename T> struct Sum { static constexpr T init() { return 0; } T operator()(T a, T b) { return a + b; } };\n"
        "template <typename T, typename OP> struct reducer { OP op; T operator()(T a, uint i) { return op(a, T(i)); } };\n"
        "template <typename T, typename OP> void reduce(device T *dst, uint t) {\n"
        "  reducer<T, OP> reduce; T v = OP::init(); dst[t] = reduce(v, t); }\n"
        + kernel("reduce<float, Sum<float>>(dst, t);"),
    )
    assert "reducer_float_Sum_float__operator_call(reduce, v, t)" in code


def test_a_structure_built_from_a_call_is_no_recursion(tmp_path):
    code = translate(
        tmp_path,
        "struct RMS { uint count; float sum; };\n"
        "float shuffle(float v, ushort d) { return simd_shuffle_down(v, d); }\n"
        "uint shuffle(uint v, ushort d) { return simd_shuffle_down(v, d); }\n"
        "RMS shuffle(RMS v, ushort d) { return RMS{shuffle(v.count, d), shuffle(v.sum, d)}; }\n"
        "RMS twice(RMS v, ushort d) { return shuffle(RMS{v.count, v.sum}, d); }\n"
        + kernel("RMS r = RMS{t, dst[t]}; r = twice(r, 1); dst[t] = r.sum;"),
    )
    assert "RMS{" in code


def switch_kernel(count):
    cases = " ".join(
        f"case {n}: dst[t] = reduce<float, {n}>(dst[t]); break;" for n in range(count)
    )
    return (
        HEADER
        + "template <typename T, uint N, typename = enable_if_t<is_floating_point_v<T>>>\n"
        "T reduce(T v) { return v + T(N); }\n" + kernel(f"switch (t) {{ {cases} }}")
    )


def test_written_template_calls_add_to_the_default_limit():
    code = MetalPreprocessor().preprocess(switch_kernel(520))
    assert "reduce_float_519" in code


def test_a_configured_limit_holds_for_written_template_calls():
    with pytest.raises(ValueError, match="limit 16"):
        MetalPreprocessor(max_template_specializations=16).preprocess(switch_kernel(20))


def test_templates_that_double_their_calls_still_reach_the_default_limit():
    source = (
        HEADER
        + "template <uint N> uint grow(uint v) { return grow<2 * N>(v) + grow<2 * N + 1>(v); }\n"
        "kernel void k(device uint* dst [[buffer(0)]]) { dst[0] = grow<1>(dst[0]); }\n"
    )
    with pytest.raises(ValueError, match="limit 528"):
        MetalPreprocessor().preprocess(source)


INDEXER = """
template <ushort D> struct indexer {
  constant const uint* dims; constant const uint* strides;
  indexer<D - 1> next {dims, strides};
  uint operator()(uint i) const { uint dim = dims[D - 1]; return (i % dim) * strides[D - 1] + next(i / dim); }
};
template <> struct indexer<1> {
  constant const uint* dims; constant const uint* strides;
  uint operator()(uint i) const { return i * strides[0]; }
};
"""


def test_functor_objects_with_state_are_called_where_they_are_built(tmp_path):
    code = translate(
        tmp_path,
        INDEXER
        + "uint locate(uint rank, uint i, constant const uint* dims, constant const uint* strides) {\n"
        "  switch (rank) {\n"
        "    case 1: return indexer<1>{dims, strides}(i);\n"
        "    default: uint at = indexer<2>{dims, strides}(i) + 1; return at; } }\n"
        + kernel(
            "dst[t] = locate(dims[2], t, dims, strides);",
            ", constant uint* dims [[buffer(1)]], constant uint* strides [[buffer(2)]]",
        ),
    )
    assert "return indexer_1__operator_call(functor_1, i);" in code
    assert "uint at = indexer_2__operator_call(functor_2, i) + 1;" in code
    assert "indexer_2{dims, strides, indexer_1{dims, strides}}" in code


def test_programs_give_their_own_types_limits(tmp_path):
    code = translate(
        tmp_path,
        "template <typename T> struct indexed { uint i; T val; };\n"
        "template <typename T> struct _numeric_limits_impl<indexed<T>> {\n"
        "  static constexpr indexed<T> lowest() { return indexed<T>{ 7, numeric_limits<T>::lowest() }; }\n"
        "  static constexpr indexed<T> max() { return indexed<T>{ 9, numeric_limits<T>::max() }; } };\n"
        "template <typename T> struct Max { static constexpr T init() { return numeric_limits<T>::lowest(); } };\n"
        + kernel(
            "indexed<float> a = Max<indexed<float>>::init(); indexed<float> b = metal::numeric_limits<indexed<float>>::max();"
            " dst[t] = float(a.i + b.i) + Max<float>::init();"
        ),
    )
    assert "return indexed_float{uint(7), as_type<float>(4286578687u)};" in code
    assert "return indexed_float{uint(9), as_type<float>(2139095039u)};" in code
    assert "return as_type<float>(4286578687u);" in code


def test_functions_that_deduce_their_arguments_build_functors_with_state(tmp_path):
    code = translate(
        tmp_path,
        INDEXER.replace("<ushort D>", "<ushort D, typename T>")
        .replace("indexer<D - 1>", "indexer<D - 1, T>")
        .replace(
            "template <> struct indexer<1>",
            "template <typename T> struct indexer<1, T>",
        )
        + "template <typename T> T locate(T rank, T i, constant const T* dims, constant const T* strides) {\n"
        "  switch (rank) { case 1: return indexer<1, T>{dims, strides}(i); default: return indexer<2, T>{dims, strides}(i); } }\n"
        "template <typename T, bool Strided> struct view { constant const T* dims; constant const T* strides; T rank;\n"
        "  T operator()(T i) const { return locate(rank, i, dims, strides); } };\n"
        "template <typename View> void walk(View view, device float* dst, uint t) { dst[t] = view(t); }\n"
        + kernel(
            "view<uint, true> v {dims, strides, dims[2]}; walk(v, dst, t);",
            ", constant uint* dims [[buffer(1)]], constant uint* strides [[buffer(2)]]",
        ),
    )
    assert "return indexer_1_uint__operator_call(functor_1, i);" in code
    assert "return indexer_2_uint__operator_call(functor_2, i);" in code
    assert "return view_uint_true" not in code


def test_instantiations_that_only_an_unused_member_calls_are_left_out(tmp_path):
    code = translate(
        tmp_path,
        "template <typename T> struct Keep { T operator()(T a, T b) thread { return a; } };\n"
        "template <typename T, typename Op> void update(device T* o, T v) { Op op; o[0] = op(v, o[0]); }\n"
        "template <typename T, enable_if_t<!is_same_v<T, uint>, bool> = true>\n"
        "void store(device T* o, T v) { update<T, Keep<T>>(o, v); }\n"
        "template <typename U> struct Sum { static constexpr constant U init = 3;\n"
        "  void atomic_update(device U* o, U v) thread { store(o, v); } };\n"
        "template <typename T, typename Op> [[kernel]] void fill(device T* o [[buffer(0)]], uint t [[thread_position_in_grid]]) { o[t] = Op::init; }\n"
        'template [[host_name("fill_float")]] [[kernel]] void fill<float, Sum<float>>(device float*, uint);\n',
    )
    assert "store" not in code and "update" not in code


def test_a_local_functor_is_no_use_of_the_template_it_is_named_like(tmp_path):
    """`reduce(value)` calls the local object, so the unused template `reduce` may stay out of the output."""
    code = translate(
        tmp_path,
        """
        template <typename T> struct Sum { static constexpr T init() { return 0; } T operator()(T a, T b) { return a + b; } };
        template <typename T, typename OP> struct Reducer { T total; T operator()(T value) { OP op; return op(total, value); } };
        template <typename T, typename OP> void reduce(device T *out, T value) {
          Reducer<T, OP> reduce{OP::init()};
          out[0] = reduce(value);
        }
        kernel void k(device float *out [[buffer(0)]], uint i [[thread_position_in_grid]]) {
          Reducer<float, Sum<float>> reduce{1.0f};
          out[i] = reduce(float(i));
        }
        """,
    )
    assert "Reducer_float_Sum_float__operator_call(reduce, float(i))" in code
    assert "OP" not in code


def test_functions_that_only_a_member_function_calls_build_functors(tmp_path):
    """`strided_index` is reached through `load(...)`, whose body calls `indexer(i)`."""
    code = translate(
        tmp_path,
        """
        template <ushort D, typename I> struct strided {
          constant const I *dims; constant const I *strides;
          strided<D - 1, I> next {dims, strides};
          I operator()(I idx) const { I dim = dims[D - 1]; I i = (idx % dim) * strides[D - 1]; idx /= dim; return i + next(idx); }
        };
        template <typename I> struct strided<1, I> {
          constant const I *dims; constant const I *strides;
          I operator()(I idx) const { return idx * strides[0]; }
        };
        template <ushort D, typename I> I strided_index(I idx, constant const I *dims, constant const I *strides) {
          strided<D, I> next {dims, strides};
          return next(idx);
        }
        template <typename I, bool S> struct indexer_t {};
        template <typename I> struct indexer_t<I, true> {
          constant const I *dims; constant const I *strides;
          I operator()(I i) const { return strided_index<2>(i, dims, strides); }
        };
        template <typename T, typename Indexer, typename I> struct loader {
          T operator()(Indexer indexer, I count, device const T *src) { T v = 0; for (I i = 0; i < count; i++) v += src[indexer(i)]; return v; }
        };
        template <typename T, ushort N, typename Indexer, typename I = uint> void reduce(Indexer indexer, constant I &count, device const T *src, device T *dst) {
          loader<T, Indexer, I> load;
          dst[0] = load(indexer, count, src) * N;
        }
        kernel void k(device float *out [[buffer(0)]], device const float *src [[buffer(1)]], constant uint *dims [[buffer(2)]],
                      constant uint *strides [[buffer(3)]], constant uint &count [[buffer(4)]]) {
          indexer_t<uint, true> indexer {dims, strides};
          reduce<float, 1>(indexer, count, src, out);
        }
        """,
    )
    assert "return strided_2_uint__operator_call(next, idx);" in code
    assert "return i + strided_1_uint__operator_call(self.next, idx);" in code


def test_a_call_with_a_member_of_the_template_argument_type_is_no_recursion(tmp_path):
    """Each instantiation of `pass_on` calls the one for the smaller type `T`, or the overload for `int`."""
    shader = tmp_path / "pass_on.cgl"
    shader.write_text("""shader main {
          generic<T> struct Indexed { uint i; T val; }
          int pass_on(int x, uint delta) { return x + int(delta); }
          generic<T> Indexed<T> pass_on(Indexed<T> iv, uint delta) {
            return Indexed<T>(pass_on(iv.i, delta), pass_on(iv.val, delta));
          }
          compute { layout(local_size_x = 1) in; void main() { int x = pass_on(1, 2u); } }
        }""")
    assert "pass_on(1, 2u)" in crosstl.translate(str(shader), "metal")


def test_overloads_with_written_arguments_are_told_apart_by_their_argument_count(
    tmp_path,
):
    """`inputs` is an array of pointers, and both overloads of `row` get the same template arguments."""
    code = translate(
        tmp_path,
        """
        template <typename U> struct Sum { static constexpr constant U init = U(0); U operator()(U a, U b) { return a + b; } };
        template <typename T, typename U, typename Op, int R = 4, int W = 4>
        void row(thread U totals[W], const device T* inputs[W], int blocks) {
          Op op;
          for (int i = 0; i < W; i++) totals[i] = Op::init;
          for (int j = 0; j < W; j++) for (int i = 0; i < R; i++) totals[j] = op(U(inputs[j][i]), totals[j]);
        }
        template <typename T, typename U, typename Op, int R = 4, int W = 4>
        void row(thread U totals[W], const device T* in, const constant size_t& size, int blocks) {
          const device T* inputs[W];
          inputs[0] = in;
          for (int i = 1; i < W; i++) inputs[i] = inputs[i - 1] + size;
          row<T, U, Op, R, W>(totals, inputs, blocks);
        }
        template <typename T, typename U, typename Op>
        [[kernel]] void looped(const device T* in [[buffer(0)]], device U* out [[buffer(1)]], constant size_t& size [[buffer(2)]], uint i [[thread_position_in_grid]]) {
          Op op;
          U total = Op::init;
          for (int r = 0; r < 3; r++) {
            U row_total;
            const device T* row_in = in + r * size;
            row<T, U, Op, 4, 1>(&row_total, &row_in, 2);
            total = op(total, row_total);
          }
          U totals[4];
          row<T, U, Op>(totals, in, size, 2);
          out[i] = total + totals[1];
        }
        template [[host_name("a")]] [[kernel]] decltype(looped<float, float, Sum<float>>) looped<float, float, Sum<float>>;
        """,
    )
    assert "row_float_float_Sum_float_4_1(&row_total, &row_in, 2);" in code
    assert "row_float_float_Sum_float_4_4_1(totals, inputs, blocks);" in code
    assert (
        "totals[j] = Sum_float__operator_call(op, float(inputs[j][i]), totals[j]);"
        in code
    )
