"""``static_assert`` conditions that name constants of a CUDA or HIP function."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

HOLDS = [
    "constexpr int N = 3; static_assert(N == 3, 'n');",
    "const int N = 3; static_assert(N == 3);",
    "constexpr int N = 3; constexpr int M = N * 2; static_assert(M > N && M % 2 == 0, 'n');",
    "constexpr unsigned N = 3u; static_assert((N << 1) == 6u, 'n');",
    "constexpr size_t N = 3; static_assert(N * sizeof(int) == 12, 'n');",
    "constexpr short N = 3; static_assert(sizeof(N) == 2, 'n');",
    "constexpr int N = 3; static_assert((N > 2 ? 4 : 5) == 4, 'n');",
    "constexpr int N = 3; static_assert((unsigned)N == 3u, 'n');",
    "constexpr int N = 3; if (o[1]) { static_assert(N == 3, 'n'); }",
    "constexpr int N = 3; { constexpr int N = 4; static_assert(N == 4, 'n'); } static_assert(N == 3, 'n');",
    "constexpr int N = 3; constexpr bool ok = N > 2; static_assert(ok, 'n');",
    "constexpr bool ok = 7; static_assert(ok == 1, 'n');",
    "constexpr bool no = false; static_assert(!no, 'n');",
    "static_assert(twice<2>() == 4, 'n');",
    "constexpr unsigned char N = 257; static_assert(N * sizeof(int) == 4, 'n');",
    "constexpr int N = (unsigned char)257; static_assert(N * sizeof(int) == 4, 'n');",
    "constexpr int N = static_cast<unsigned short>(65538); static_assert(N == 2, 'n');",
    "constexpr signed char N = 255; constexpr int M = N + 2; static_assert(M == 1, 'n');",
    "constexpr unsigned char N = -1; static_assert(N == 255, 'n');",
    "constexpr int N = (bool)7; static_assert(N == 1, 'n');",
    "constexpr char N = 100; static_assert(N == 100, 'n');",
    # The usual arithmetic conversions.
    "constexpr unsigned N = 5; constexpr unsigned M = N % -2; static_assert(M * sizeof(int) == 20, 'n');",
    "constexpr unsigned char N = 5; constexpr unsigned M = N % -2; static_assert(M * sizeof(int) == 4, 'n');",
    "constexpr unsigned N = 1; static_assert(!(N > -1), 'n');",
    "constexpr unsigned short N = 1; static_assert(N > -1, 'n');",
    "constexpr unsigned N = 0xFFFFFFFFu; constexpr unsigned M = N + 2; static_assert(M == 1, 'n');",
    "constexpr size_t N = 0xFFFFFFFFu; static_assert(N + 2 == 4294967297, 'n');",
    "constexpr int N = 3; static_assert((N > 2 ? -1 : 1u) > 0, 'n');",
    "constexpr long N = -1; static_assert(N < 1u, 'n');",
    "constexpr int N = -1; static_assert(!(N < 1u), 'n');",
    "constexpr short N = 3; static_assert(sizeof(N) * N == 6, 'n');",
    "constexpr int N = 0; static_assert(N == 0 || 4 / N == 1, 'n');",
    "constexpr int N = 0; static_assert((N > 0 ? 4 / N : 4) == 4, 'n');",
    "constexpr int N = -1; static_assert((N ? N : 4 / 0u) > 0, 'n');",
    "static_assert(factorial(5) == 120, 'n');",
    "static_assert(size_of<unsigned char, 1>() == 1, 'n');",
    # A function that crashed the HIP importer.
    "constexpr int N = negated(-2); static_assert(N == 2, 'n');",
    # A value parameter of a template has its declared type.
    "static_assert(is_above<unsigned, 1>() == 0, 'n');",
    "static_assert(is_above<unsigned char, 1>() == 1, 'n');",
    "static_assert(is_above<long, 1>() == 1, 'n');",
]
FAILS = [
    ("constexpr int N = 3; static_assert(N == 4, 'four');", r"four \(condition"),
    ("constexpr bool ok = 1 > 2; static_assert(ok, 'order');", r"order \(condition"),
    (
        "constexpr int N = 4; { constexpr int N = 3; static_assert(N == 4, 'inner'); }",
        r"inner \(condition",
    ),
    (
        "constexpr unsigned char N = 257; static_assert(N * sizeof(int) == 1028, 'narrow');",
        r"narrow \(condition",
    ),
    (
        "constexpr int N = (unsigned char)257; static_assert(N * sizeof(int) == 1028, 'cast');",
        r"cast \(condition",
    ),
    (
        "constexpr unsigned N = 5; constexpr unsigned M = N % -2; static_assert(M * sizeof(int) == 4, 'rem');",
        r"rem \(condition",
    ),
    (
        "constexpr unsigned N = 1; static_assert(N > -1, 'signcmp');",
        r"signcmp \(condition",
    ),
    ("static_assert(is_above<unsigned, 1>(), 'above');", r"above \(condition"),
    # The sign of a plain char is not known here.
    ("constexpr char N = 200; static_assert(N == 200, 'n');", "N is not an integer"),
    # An overflow is no constant expression.
    (
        "constexpr int N = 2147483647; static_assert(N + 1 < 0, 'n');",
        "N is not an integer",
    ),
    # Reading a volatile object is no constant expression.
    (
        "const volatile int N = 4; static_assert(N * sizeof(int) == 16, 'n');",
        "N is not an integer",
    ),
    (
        "const volatile int N = 4; static_assert(N * sizeof(int) == 15, 'n');",
        "N is not an integer",
    ),
    # Not a constant expression in C++ either.
    ("int N = 3; static_assert(N == 3, 'n');", "N is not an integer constant"),
]


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(body, target="opengl"):
        path = tmp_path / f"kernel.{request.param}"
        body = body.replace("'", '"')
        path.write_text(f"""
using Count = unsigned;
struct Pair {{ unsigned v; }};
template <unsigned short N> struct Block {{
    static __device__ constexpr int size() {{ constexpr auto M = N; return sizeof(M); }}
}};
struct Other {{
    template <unsigned short N> static __device__ constexpr int size() {{ constexpr auto M = N; return sizeof(M); }}
}};
template <unsigned short N> __device__ int extent() {{ float a[N - 2 < 0 ? 4 : 8]; a[1] = 2; return a[1]; }}
template <int N> __device__ constexpr int twice() {{
    constexpr int M = N * 2;
    static_assert(M > N, "positive");
    return M;
}}
template <class T, T N> __device__ constexpr int is_above() {{ return N > -1; }}
template <class T, T N> __device__ constexpr int size_of() {{ return sizeof(N); }}
__device__ constexpr int negated(int n) {{ return -n; }}
__device__ constexpr int factorial(int n) {{ return n <= 1 ? 1 : n * factorial(n - 1); }}
__global__ void k(int* o) {{ {body} o[0] = twice<3>(); }}
""")
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


@pytest.mark.parametrize("body", HOLDS)
def test_an_assertion_that_holds_leaves_no_trace(translate, body):
    assert "static_assert" not in translate(body)


@pytest.mark.parametrize("body, message", FAILS)
def test_one_that_does_not_hold_is_reported(translate, body, message):
    with pytest.raises(Exception, match=message):
        translate(body)


@pytest.mark.parametrize("target", ["metal", "directx", "wgsl", "cuda", "hip"])
def test_the_constant_itself_stays_as_it_was(translate, target):
    plain = "constexpr int N = 3; o[1] = N;"
    assert translate(plain + " static_assert(N == 3, 'n');", target) == translate(
        plain, target
    )


@pytest.mark.parametrize(
    "declaration, size",
    [
        ("constexpr unsigned char N = 257;", 1),
        ("constexpr int N = (unsigned char)258;", 2),
        ("const unsigned short N = 65539;", 3),
    ],
)
def test_an_array_size_is_converted_too(translate, declaration, size):
    code = translate(f"{declaration} int a[N]; a[0] = 3; o[1] = a[0];", "metal")
    assert f"int a[{size}];" in code


# Declarations of variables whose values are not known, and the size of what ``true ? 1 : y`` gives with each.
VARIABLES = [
    ("unsigned y = o[1];", 4, True),
    ("const unsigned y = o[1];", 4, True),
    ("unsigned x = o[1]; unsigned& y = x;", 4, True),
    ("Count y = o[1];", 4, True),
    ("using Local = unsigned; Local y = o[1];", 4, True),
    ("int y = o[1]; o[2] = y; { } unsigned z = 1; { unsigned y = z;", 4, True),
    ("size_t y = o[1];", 8, True),
    ("long y = o[1];", 8, False),
    ("int y = o[1];", 4, False),
    ("unsigned short y = o[1];", 4, False),
    ("signed char y = o[1];", 4, False),
    ("bool y = o[1];", 4, False),
]


@pytest.mark.parametrize("expression", ["true ? 1 : y", "false ? y : 1"])
@pytest.mark.parametrize("declaration, size, is_unsigned", VARIABLES)
def test_a_variable_gives_its_type_to_a_choice(
    translate, declaration, size, is_unsigned, expression
):
    body = (
        f"{declaration} constexpr auto M = {expression}; static_assert(CONDITION, 'm');"
    )
    body += " }" * (body.count("{") - body.count("}"))
    above = "!(M > -1)" if is_unsigned else "M > -1"
    for condition in (above, f"sizeof(M) == {size}", "M == 1"):
        assert "static_assert" not in translate(body.replace("CONDITION", condition))
        with pytest.raises(Exception, match=r"m \(condition false\)"):
            translate(body.replace("CONDITION", f"!({condition})"))


@pytest.mark.parametrize("other", ["f", "s.v", "o[1]", "g"])
@pytest.mark.parametrize("suffix", [".cu", ".hip"])
def test_a_choice_without_a_known_type_is_not_decided(tmp_path, other, suffix):
    """Of ``true ? 1 : other`` only the value is known."""
    path = tmp_path / f"kernel{suffix}"

    def assertion(condition):
        path.write_text(
            "struct Pair { unsigned v; };\n__global__ void k(int* o) { float f = 1; Pair s; s.v = 1; auto g = f;"
            f' constexpr auto M = true ? 1 : {other}; static_assert({condition}, "m"); }}'
        )
        code = crosstl.translate(str(path), backend="cgl", format_output=False)
        return code.partition("static_assert(")[2].partition(', "m"')[0]

    for condition in ("M > -1", "!(M > -1)", "sizeof(M) == 4"):
        assert assertion(condition) not in ("true", "false", "")
    assert assertion("(int)M == 1") == "true"
    assert assertion("(int)M == 2") == "false"


# The types of a value parameter and its argument, with the size of the type and whether ``N > -1`` holds.
PARAMETERS = [
    ("unsigned short N", "1", 2, True),
    ("const unsigned short N", "1", 2, True),
    ("Small N", "1", 2, True),
    ("uint8_t N", "200", 1, True),
    ("bool N", "true", None, True),
    ("short N", "3", 2, True),
    ("long N", "1", 8, True),
    ("size_t N", "1", 8, False),
    ("unsigned N", "1", 4, False),
    ("int N", "1", 4, True),
    ("class T, T N", "unsigned char, 1", 1, True),
    ("auto N", "1u", 4, False),
]
# Bodies that ask for the type of ``N``: with ``sizeof``, and as an operand.
USES = {
    "an initializer": ("constexpr auto M = N; return sizeof(M);", "size"),
    "a const initializer": ("const auto M = N; return sizeof(M);", "size"),
    "a copy": ("constexpr auto M = N; constexpr auto Q = M; return sizeof(Q);", "size"),
    "a choice": ("constexpr auto M = true ? N : N; return sizeof(M);", "size"),
    "a comparison": ("constexpr auto M = N; return M > -1;", "above"),
    "an operand": ("return N > -1;", "above"),
    "a size": ("return sizeof(true ? N : N);", "size"),
    "a tested variable": ("if (auto M = N; M > -1) return 1; return 0;", "above"),
    "an ordinary variable": ("auto x = N; return sizeof(x);", "size"),
    "an ordinary operand": ("auto x = N; return x > -1;", "above"),
    "a computed type": (
        "constexpr decltype(true ? N : N) M = N; return M > -1;",
        "above",
    ),
    "a declared type": ("constexpr decltype(N) M = N; return M > -1;", "above"),
    "a result": ("return value<PARAMETER>() > -1;", "above"),
    "an argument": ("return size(N);", "size"),
}


@pytest.mark.parametrize("use", USES)
@pytest.mark.parametrize("parameters, arguments, size, is_above", PARAMETERS)
def test_a_value_parameter_keeps_its_type(
    tmp_path, parameters, arguments, size, is_above, use
):
    body, asked = USES[use]
    if size is None and asked == "size":
        pytest.skip("CrossGL gives a bool no size")
    names = ", ".join(part.split()[-1] for part in parameters.split(","))
    body = body.replace("PARAMETER", names)
    expected = size if asked == "size" else int(is_above)
    path = tmp_path / "kernel.cu"
    source = (
        "#include <stdint.h>\nusing Small = unsigned short;\n"
        "template <class T> __device__ constexpr int size(T x) { return sizeof(T); }\n"
        f"template <{parameters}> __device__ constexpr auto value() {{ return N; }}\n"
        f"template <{parameters}> __device__ constexpr int f() {{ {body} }}\n"
        f'__global__ void k(int* o) {{ static_assert(f<{arguments}>() RELATION {expected}, "m"); o[0] = 7; }}'
    )
    for suffix in (".cu", ".hip"):
        path = path.with_suffix(suffix)
        path.write_text(source.replace("RELATION", "=="))
        code = crosstl.translate(str(path), backend="opengl", format_output=False)
        assert "static_assert" not in code
        path.write_text(source.replace("RELATION", "!="))
        with pytest.raises(Exception, match=r"m \(condition false\)"):
            crosstl.translate(str(path), backend="opengl", format_output=False)


def test_a_value_parameter_keeps_its_type_in_a_structure(translate):
    body = "static_assert(Block<1>::size() == {}, 'm'); static_assert(Other::size<1>() == 2, 'm');"
    assert "static_assert" not in translate(body.format(2))
    with pytest.raises(Exception, match=r"m \(condition false\)"):
        translate(body.format(4))


def test_an_extent_has_the_type_of_a_value_parameter(translate):
    code = translate("o[1] = extent<1>();", "metal")
    assert "float a[4];" in code


# More bodies whose result tells the type of ``N`` in the code that is made from the template.
STORED = {
    **USES,
    "itself": ("return sizeof(N);", "size"),
    "braces": ("auto M{N}; return sizeof(M);", "size"),
    "a reference": ("const auto& M = N; return M > -1;", "above"),
    "a second copy": ("auto M = N; auto Q = M; return sizeof(Q);", "size"),
    "a difference": ("return N - 300 < 0;", "above"),
    "a variable's difference": ("auto M = N; return M - 300 < 0;", "above"),
    "a computed variable": ("auto M = N - 300; return M < 0;", "above"),
    "an overload": ("return is_signed(N + 0) + sizeof(N) - sizeof(N);", "above"),
    "parentheses": ("auto M(N); return sizeof(M);", "size"),
}


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("parameters, arguments, size, is_above", PARAMETERS)
def test_a_kernel_stores_the_value_that_it_checked(
    tmp_path, parameters, arguments, size, is_above, target, suffix
):
    names = ", ".join(part.split()[-1] for part in parameters.split(","))
    functions, checks, stores, expected = [], [], [], []
    for body, asked in STORED.values():
        if size is None and (asked == "size" or "sizeof" in body):
            continue
        index = len(expected)
        expected.append(size if asked == "size" else int(is_above))
        functions.append(
            f"template <{parameters}> __device__ constexpr int f{index}() "
            f"{{ {body.replace('PARAMETER', names)} }}"
        )
        call = f"f{index}<{arguments}>()"
        checks.append(f'static_assert({call} == {expected[-1]}, "m");')
        stores.append(f"o[{index}] = {call};")
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        "#include <stdint.h>\nusing Small = unsigned short;\n"
        "template <class T> __device__ constexpr int size(T x) { return sizeof(T); }\n"
        "__device__ constexpr int is_signed(int x) { return 1; }\n"
        "__device__ constexpr int is_signed(long x) { return 1; }\n"
        "__device__ constexpr int is_signed(unsigned x) { return 0; }\n"
        "__device__ constexpr int is_signed(unsigned long x) { return 0; }\n"
        f"template <{parameters}> __device__ constexpr auto value() {{ return N; }}\n"
        + "\n".join(functions)
        + '\nextern "C" __global__ void k(int* o) {\n'
        + "\n".join(checks + stores)
        + "\n}\n"
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    count = len(expected)
    code += f"""
float* o;
void compute_main() {{ int v[{count}]; k(v); for (int i = 0; i < {count}; ++i) o[i] = v[i]; }}
"""
    assert run_on_host(tmp_path, code, {"o": [-1] * count})["o"] == expected


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "parameters, argument, body, expected",
    [
        ("int N", "-5", "return -N;", 5),
        ("int N", "-5", "return 1 - -N;", -4),
        ("signed char N", "-128", "auto M = -N; return M;", 128),
        ("unsigned char N", "255", "auto M = N; ++M; return M;", 0),
        ("unsigned char N", "255", "auto M = N + 1; return M;", 256),
        ("unsigned short N", "1", "return sizeof(-N) + sizeof(true ? ~N : N);", 8),
        ("long N", "5000000000", "return N >> 32;", 1),
        (
            "size_t N",
            "3",
            "int s = 0; for (int i = 0; i < N; ++i) s += N; return s;",
            9,
        ),
        ("short N", "2", "int a[4] = {1, 2, 3, 4}; return a[N];", 3),
        ("short N", "2", "switch (2) { case N: return 5; default: return 6; }", 5),
    ],
)
def test_the_value_of_a_parameter_in_generated_code(
    tmp_path, parameters, argument, body, expected, suffix
):
    path = tmp_path / f"kernel{suffix}"
    path.write_text(
        f"template <{parameters}> __device__ int f() {{ {body} }}\n"
        f'extern "C" __global__ void k(int* o) {{ o[0] = f<{argument}>(); }}\n'
    )
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += "\nfloat* o;\nvoid compute_main() { int v; k(&v); o[0] = v; }\n"
    assert run_on_host(tmp_path, code, {"o": [-1]})["o"] == [expected]


VOLATILE = "volatile int n = 1; "


@pytest.mark.parametrize("suffix", [".cu", ".hip"])
@pytest.mark.parametrize(
    "parameter, body, reads, holds",
    [
        (
            "bool x",
            VOLATILE + "if (x) return n; return 3;",
            "g(true) == 1",
            "g(false) == 3",
        ),
        ("bool x", VOLATILE + "return x ? n : 3;", "g(true) == 1", "g(false) == 3"),
        ("bool x", VOLATILE + "return x || n;", "g(false)", "g(true)"),
        (
            "bool x",
            VOLATILE + "if (x) return n; return sizeof(n);",
            "g(true) == 1",
            "g(false) == 4",
        ),
        (
            "bool x",
            VOLATILE + "volatile int& r = n; return x ? r : 3;",
            "g(true) == 1",
            "g(false) == 3",
        ),
        (
            "bool x",
            "int m = 1; const volatile auto n = m; return x ? n : 3;",
            "g(true) == 1",
            "g(false) == 3",
        ),
        ("volatile int n", "return n;", "g(1) == 1", None),
        ("volatile int n", "return sizeof(n);", None, "g(1) == 4"),
        (
            "bool x",
            "{ volatile int n = 1; } int n = 2; return n;",
            None,
            "g(true) == 2",
        ),
    ],
)
def test_a_volatile_read_is_no_constant(
    tmp_path, parameter, body, reads, holds, suffix
):
    def translated(condition):
        path = tmp_path / f"kernel{suffix}"
        path.write_text(
            f"__device__ constexpr int g({parameter}) {{ {body} }}\n"
            'extern "C" __global__ void k(int* o) '
            f'{{ static_assert({condition}, "read"); o[0] = 7; }}\n'
        )
        return crosstl.translate(str(path), backend="opengl", format_output=False)

    if holds is not None:
        assert "static_assert" not in translated(holds)
    if reads is not None:
        with pytest.raises(Exception, match="reads the volatile variable '[nr]'"):
            translated(reads)
