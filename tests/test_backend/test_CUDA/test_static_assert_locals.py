"""``static_assert`` conditions that name constants of a CUDA or HIP function."""

import pytest

import crosstl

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
