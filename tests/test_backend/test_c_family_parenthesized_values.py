"""``(N) - 1`` and ``(T) -1`` in CUDA and HIP: a value in parentheses before an operator, and a cast ([expr.cast]).

The expected values are those of the same C++ program compiled with GCC.
"""

import pytest

import crosstl
from crosstl.backend.CUDA.parenthesized_values import declared_names
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SUFFIXES = (".cu", ".hip")
PROGRAM = """
#define NN 9
constexpr int C = 3; enum E { X = 2, Y };
typedef int Idx; using U32 = unsigned; typedef float F;
struct T { static constexpr int M = 4; using Real = short; int Q; };
namespace n { constexpr int W = 8; typedef long long Num; }
template <int S> struct Conf { static constexpr int Size = S * 3; int q; };
__device__ int larger(int A, int B) { return (A) > (B) ? (A) : (B); }
template <typename TT, int NT> __device__ int read(int u, int* p) {
  int V = 7; T t; t.Q = 3; int Arr[2] = {1, 6};
  return EXPRESSION;
}
__global__ void compute_main(float* o) {
  int p[12]; for (int i = 0; i < 12; i++) p[i] = i * i + 1;
  o[0] = read<short, 6>(4, p); o[1] = read<short, 6>(-3, p);
}
"""
CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
# Values by what declares them.
VALUES = {
    "constant": ("C", 3),
    "enumerator": ("X", 2),
    "qualified enumerator": ("E::Y", 3),
    "static member": ("T::M", 4),
    "static member of a template": ("Conf<2>::Size", 6),
    "constant of a namespace": ("n::W", 8),
    "macro": ("NN", 9),
    "local variable": ("V", 7),
    "element": ("Arr[1]", 6),
    "field": ("t.Q", 3),
    "template argument": ("NT", 6),
}
# Expressions with a value ``c`` in parentheses, and their results for ``u``.
EXPRESSIONS = {
    "(N) + u": lambda c, u: c + u,
    "(N) - u": lambda c, u: c - u,
    "(N) * u": lambda c, u: c * u,
    "(N) & u": lambda c, u: c & u,
    "(N) - (u) * 2": lambda c, u: c - u * 2,
    "(N) < u": lambda c, u: c < u,
    "(N) <= u || u == -3": lambda c, u: c <= u or u == -3,
    "(N) == 3 ? 1 : 2": lambda c, u: 1 if c == 3 else 2,
    "u > 0 ? (N) : 1": lambda c, u: c if u > 0 else 1,
    "(int)(N) - u": lambda c, u: c - u,
    "(int)(N) >= u": lambda c, u: c >= u,
    "p[(N)]": lambda c, u: c * c + 1,
    "p[(N) - 1]": lambda c, u: (c - 1) ** 2 + 1,
    "larger((N), (N) + u)": lambda c, u: max(c, c + u),
}
CASTS = {
    "(Idx) -u + 1": [-3, 4],
    "(U32) -u > 3u": [1, 0],
    "(int)((F) -u * 0.5f)": [-2, 1],
    "(TT) *p + (TT) -u": [-3, 4],
    "(TT)(u - 70000)": [-4460, -4467],
    "(T::Real)(u + 70000)": [4468, 4461],
    "(T::Real) -u": [-4, 3],
    "(int)((n::Num) +u << 33 >> 33)": [4, -3],
    "(const Idx) ~u": [-5, 2],
}


def results(tmp_path, suffix, expression):
    path = tmp_path / f"program{suffix}"
    path.write_text(PROGRAM.replace("EXPRESSION", expression), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    return host.run_on_host(tmp_path, code + CALLER, {"result": [0.0, 0.0]})["result"]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("kind", VALUES)
def test_a_value_in_parentheses_is_not_a_cast(tmp_path, suffix, kind):
    name, value = VALUES[kind]
    # All expressions in one program; the digits of the sum tell them apart.
    parts, expected = [], [0, 0]
    for index, (text, result) in enumerate(EXPRESSIONS.items(), 3):
        parts.append(f"((int)({text.replace('N', name)}) * {index * index})")
        for at, u in enumerate((4, -3)):
            expected[at] += int(result(value, u)) * index * index
    assert results(tmp_path, suffix, " + ".join(parts)) == expected


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("expression", CASTS)
def test_a_type_in_parentheses_is_a_cast(tmp_path, suffix, expression):
    assert results(tmp_path, suffix, expression) == CASTS[expression]


@pytest.mark.parametrize(
    "source, values, types",
    [
        ("int a ; Foo b = a * c ;", {"a", "b", "c"}, set()),
        (
            "template < typename T , int N > struct S { T x ; } ;",
            {"N", "x"},
            {"T", "S"},
        ),
        (
            "typedef struct { int x ; } P ; typedef int ( * Fn ) ( int ) ;",
            {"x"},
            {"P", "Fn"},
        ),
        ("enum class G : int { A , B = 2 } ; enum H h ;", {"A", "B"}, {"G", "H"}),
        # One that is both, in different templates, tells nothing.
        ("template < int T > f ( ) ; template < typename T > g ( ) ;", set(), {"T"}),
        ("return a ; case b : new C ( 1 ) ; x = y * D ( 2 ) ;", set(), {"C", "D"}),
    ],
)
def test_the_declared_names(source, values, types):
    found_values, found_types = declared_names(source.split())
    assert values <= found_values
    assert not types & found_values
    assert not values & found_types
