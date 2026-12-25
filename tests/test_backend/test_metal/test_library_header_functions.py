"""Functions of large Metal headers: prototypes, name lookup, array parameters and definitions no kernel uses."""

import textwrap

import pytest

import crosstl
from crosstl.translator.codegen.call_graph import RecursionUnsupportedError

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = "kernel void k(device float* o [[buffer(0)]], uint i [[thread_position_in_grid]]) {{ {} }}\n"


def _translate(tmp_path, source, backend="metal"):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + textwrap.dedent(source), encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


def test_a_functor_variable_does_not_hide_a_function_of_another_scope(tmp_path):
    output = _translate(
        tmp_path,
        """\
        struct neg_op { template <typename T> T operator()(const T a) { return -a; } };
        kernel void one(device float* o [[buffer(0)]]) { neg_op f; o[0] = f(o[1]); }
        inline float f(float a, float b) { return a + b; }
        kernel void two(device float* o [[buffer(0)]]) { o[0] = f(o[1], 2.0f); }
        """,
    )

    assert "o[0] = neg_op__operator_call__float(f, o[1]);" in output
    assert "o[0] = f(o[1], 2.0);" in output


def test_a_prototype_does_not_compete_with_its_definition(tmp_path):
    output = _translate(
        tmp_path,
        """\
        namespace lib {
        template <typename T, enable_if_t<is_floating_point_v<T>, bool> = true>
        T decay(const T x);
        // Another header defines it.
        template <typename U, enable_if_t<is_floating_point_v<U>, bool> = true>
        U decay(const U value) { return exp(-value); }
        }
        kernel void k(device float* o [[buffer(0)]]) { o[0] = lib::decay(o[1]); }
        """,
    )

    assert "inline float decay_float(float value)" in output
    assert "o[0] = decay_float(o[1]);" in output


def test_an_alias_template_constructs_a_member_call_argument(tmp_path):
    output = _translate(
        tmp_path,
        """\
        template <typename T> struct wide { using type = T; };
        template <> struct wide<half2> { using type = float2; };
        template <typename T> using wide_t = typename wide<T>::type;
        struct mul_op {
            float2 operator()(float2 a, float2 b) { return a * b; }
            half2 operator()(half2 a, half2 b) {
                mul_op f;
                return half2(f(wide_t<half2>(a), wide_t<half2>(b)));
            }
        };
        kernel void k(device half2* o [[buffer(0)]]) { mul_op f; o[0] = f(o[1], o[2]); }
        """,
    )

    assert (
        "half2(mul_op__operator_call__metal_overload_1(f, float2(a), float2(b)))" in (
            output
        )
    )


@pytest.mark.parametrize("element", ["half", "bfloat", "float"])
def test_a_return_type_enabler_over_a_variable_template(tmp_path, element):
    output = _translate(
        tmp_path,
        f"""\
        template <typename T> constexpr constant bool is_real_v = ::metal::is_floating_point_v<T> && ::metal::is_scalar_v<T>;
        template <typename T> inline ::metal::enable_if_t<is_real_v<T>, T> twice(T a) {{ return a + a; }}
        kernel void k(device {element}* o [[buffer(0)]]) {{ o[0] = twice(o[1]); }}
        """,
    )

    assert f"inline {element} twice_{element}({element} a)" in output


NAMESPACES = """\
namespace lib { namespace random {
namespace philox { inline uint4 draw(long seed, long index) { return uint4(uint(seed), uint(index), 1u, 2u); } }
inline float draw(long seed, long index) { auto v = philox::draw(seed, index); return float(v.x); }
struct Engine {
    long seed;
    long index;
    float next() { return draw(seed, index++); }
    float skip() { return float(philox::draw(seed, index).y); }
};
}}
kernel void k(device float* o [[buffer(0)]]) {
    lib::random::Engine engine = {1, 2};
    uint4 r = lib::random::philox::draw(3, 4);
    o[0] = float(r.x) + lib::random::draw(5, 6) + engine.next() + engine.skip();
}
"""


def test_functions_of_one_signature_in_nested_namespaces(tmp_path):
    output = _translate(tmp_path, NAMESPACES)

    assert "inline uint4 draw__metal_overload_1(" in output
    assert "uint4 v = draw__metal_overload_1(seed, index);" in output
    assert "return draw__metal_overload_2(self.seed, self.index++);" in output
    assert "return float(draw__metal_overload_1(self.seed, self.index).y);" in output
    assert "uint4 r = draw__metal_overload_1(3, 4);" in output


@pytest.mark.parametrize("qualifier", ["metal::", "::metal::"])
@pytest.mark.parametrize(
    "call",
    [
        "ldexp(a, 3)",
        "fdim(a, b)",
        "nextafter(a, b)",
        "absdiff(m, n)",
        "hadd(m, n)",
        "rhadd(m, n)",
        "mad24(m, n, m)",
        "madhi(m, n, m)",
        "madsat(m, n, m)",
        "mul24(m, n)",
        "mulhi(m, n)",
        "rotate(m, n)",
        "addsat(m, n)",
        "subsat(m, n)",
    ],
)
def test_a_qualified_library_function_is_the_unqualified_one(tmp_path, qualifier, call):
    source = "float a = o[1]; float b = o[2]; int m = int(a); int n = int(b); o[0] = {} + a + b + m + n;"

    qualified, plain = (
        _translate(tmp_path, KERNEL.format(source.format(text)))
        for text in (qualifier + call, call)
    )

    assert qualified == plain
    assert call in plain


def test_a_source_function_keeps_a_qualified_library_call_apart(tmp_path):
    with pytest.raises(ValueError, match="hadd"):
        _translate(
            tmp_path,
            "namespace own { int hadd(int a, int b) { return a; } }\n"
            + KERNEL.format("o[0] = own::hadd(1, 2) + metal::hadd(3, 5);"),
        )


ARRAY_PARAMETER = """\
static inline float series(float x, {space}const float terms[], const int count) {{
    float sum = 0;
    for (int n = 0; n < count; ++n) {{ sum = sum * x + terms[n]; }}
    return sum;
}}
"""


@pytest.mark.parametrize(
    "backend, declared",
    [
        ("metal", "series(float x, const thread float* terms, int count)"),
        ("directx", "series(float x, const float terms[3], int terms_base, int count)"),
    ],
)
def test_an_array_parameter_without_a_size_is_a_pointer(tmp_path, backend, declared):
    output = _translate(
        tmp_path,
        ARRAY_PARAMETER.format(space="")
        + KERNEL.format(
            "const float T[] = {1.0f, 2.0f, 3.0f}; o[i] = series(o[i], T, 3);"
        ),
        backend,
    )

    assert declared in output


def test_an_array_parameter_keeps_its_address_space(tmp_path):
    output = _translate(
        tmp_path,
        ARRAY_PARAMETER.format(space="device ")
        + KERNEL.format("o[i] = series(o[i], o, 3);"),
    )

    assert "series(float x, const device float* terms, int count)" in output


RECURSION = """\
float upper(float x);
float lower(float x) { return x > 10 ? exp(upper(x)) : x * x; }
float upper(float x) { return x < 10 ? log(lower(x)) : x; }
float caller(float x) { return upper(x); }
float helper(float x) { return x + 1; }
"""


@pytest.mark.parametrize("backend", ["metal", "wgsl", "vulkan", "slang"])
def test_recursion_that_no_entry_point_reaches_is_left_out(tmp_path, backend):
    output = _translate(
        tmp_path, RECURSION + KERNEL.format("o[i] = helper(o[i]);"), backend
    )

    for name in ("upper", "lower", "caller"):
        assert name not in output


def test_recursion_an_entry_point_reaches_is_refused(tmp_path):
    with pytest.raises(RecursionUnsupportedError, match="upper"):
        _translate(tmp_path, RECURSION + KERNEL.format("o[i] = caller(o[i]);"))


def test_a_library_without_an_entry_point_keeps_its_recursion(tmp_path):
    with pytest.raises(RecursionUnsupportedError, match="upper"):
        _translate(tmp_path, RECURSION)


GENERIC = """\
template <typename T> struct wide { using type = T; };
template <> struct wide<half> { using type = float; };
template <typename T> T root(T x) {
    using acc = typename wide<T>::type;
    return T(precise::sqrt(acc(x)));
}
"""


def test_an_unused_generic_definition_that_cannot_be_carried_is_left_out(tmp_path):
    output = _translate(tmp_path, GENERIC + KERNEL.format("o[i] = 1;"))

    assert "root" not in output


def test_a_library_of_such_definitions_is_refused(tmp_path):
    with pytest.raises(ValueError):
        _translate(tmp_path, GENERIC)
