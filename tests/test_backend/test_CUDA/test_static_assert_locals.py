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
]
FAILS = [
    ("constexpr int N = 3; static_assert(N == 4, 'four');", r"four \(condition"),
    ("constexpr bool ok = 1 > 2; static_assert(ok, 'order');", r"order \(condition"),
    (
        "constexpr int N = 4; { constexpr int N = 3; static_assert(N == 4, 'inner'); }",
        r"inner \(condition",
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
