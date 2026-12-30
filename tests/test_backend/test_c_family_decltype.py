"""The types that ``decltype(x)`` and ``__typeof__(x)`` name in CUDA and HIP programs (C++17 [dcl.type.decltype]).

The expected sizes and values are those of the same C++ program compiled with GCC.
"""

import pytest

import crosstl
from crosstl.backend.import_refusals import ImportRefused
from tests.test_translator import test_cuda_hip_matrix_helpers as host

SUFFIXES = (".cu", ".hip")
PROGRAM = """
struct Pair { short n; float f; short b[2];
  __device__ short& first() { return b[0]; }
  __device__ short last() const { return b[1]; }
  __device__ short& operator[](int i) { return b[i]; } };
enum Mode { low, high = 5 };
__device__ short narrow(int x) { return x; }
__device__ short pick(short x) { return x; }
__device__ float pick(float x) { return x; }
__device__ short& at(short* p, int i) { return p[i]; }
template <typename T> __device__ T same(T x) { return x; }
const short base = 3;
DECLARATIONS
__global__ void compute_main(float* o) {
  short s = 3; int n = 3; unsigned u = 4; unsigned char c = 250; float f = 1.5f; bool t = true; long long l = 5;
  const short z = 9; short a[2] = {1, 2}; short* q = a; Mode mode = high; Pair p{1, 2.5f, {4, 5}};
  BODY
}
"""
CALLER = """
static float* result;
void compute_main() { compute_main(result); }
"""
# The size of each type, and whether 7 / 2 has a fraction in it.
TYPES = {
    "s": (2, False),
    "(short)1": (2, False),
    "short(1)": (2, False),
    "static_cast<short>(1)": (2, False),
    "(unsigned char)n": (1, False),
    "1.5f": (4, True),
    "1.5": (8, True),
    "3LL": (8, False),
    "'a'": (1, False),
    "')'": (1, False),
    "'a' + 1": (4, False),
    "s + s": (4, False),
    "s + 0.5f": (4, True),
    "l * n": (8, False),
    "s << 1": (4, False),
    "-c": (4, False),
    "s++": (2, False),
    "p.n": (2, False),
    "p.f": (4, True),
    "Pair{}.n": (2, False),
    "p.last()": (2, False),
    "narrow(1)": (2, False),
    "narrow(narrow(narrow(1)))": (2, False),
    "((((s + 1))))": (4, False),
    "pick(s)": (2, False),
    "pick(f)": (4, True),
    "same(s)": (2, False),
    "same(same(f))": (4, True),
    "t ? s : (short)2": (2, False),
    "t ? n : 1.5f": (4, True),
    "t ? s : c": (4, False),
    "t ? n : t ? s : 2.5": (8, True),
    "s, (short)1": (2, False),
    "sizeof(int)": (8, False),
    "decltype(s)(1)": (2, False),
    "std::declval<short>()": (2, False),
    "std::declval<short>() + std::declval<float>()": (4, True),
    "std::fabs(1.5f)": (4, True),
    "sqrt(2.0)": (8, True),
    "q - q": (8, False),
    "mode + 1": (4, False),
    "t ? mode : 2": (4, False),
    "base": (2, False),
    "base + 0.5f": (4, True),
}
# Declarations of a reference ``x``, and the object that it names.
REFERENCES = {
    "decltype(a[0]) x = a[1];": "a[1]",
    "decltype(*q) x = a[1];": "a[1]",
    "decltype((s)) x = s;": "s",
    "decltype((p.n)) x = p.n;": "p.n",
    "decltype(p.b[0]) x = p.b[1];": "p.b[1]",
    "decltype(p[0]) x = p[1];": "p.b[1]",
    "decltype(p.first()) x = p.first();": "p.b[0]",
    "decltype(at(a, 0)) x = at(a, 1);": "a[1]",
    "decltype(++s) x = s;": "s",
    "decltype(s = 1) x = s;": "s",
    "decltype(s += 1) x = s;": "s",
    "decltype(t ? s : s) x = s;": "s",
    "short& r = s; decltype(t ? r : s) x = s;": "s",
    "decltype(n, s) x = s;": "s",
    "decltype((short&)s) x = s;": "s",
    "decltype((s))& x = s;": "s",
    "decltype(a[0]) y = a[0]; decltype(y) x = a[1];": "a[1]",
    "decltype(auto) x = a[1];": "a[1]",
}
# Declarations of an ``x`` that is an object of its own, with the value of ``s``.
OBJECTS = [
    "decltype(s) x = s;",
    "decltype(narrow(1)) x = narrow(s);",
    "decltype(p.last()) x = s;",
    "decltype(t ? s : (short)2) x = s;",
    "std::remove_reference_t<decltype(a[0])> x = s;",
    "typename std::remove_reference<decltype(a[0])>::type x = s;",
    "std::decay_t<decltype((z))> x = s;",
    "__typeof__(s) x = s;",
    "__typeof__((s)) x = s;",
    "__typeof__(a[0]) x = s;",
    "__typeof__(short) x = s;",
]
# Other places for the type: what stands in front of the kernel, its statements and its first results.
PLACES = {
    "alias": ("", "using T = decltype(s); T x = n + 70000; o[0] = x;", [4467]),
    "typedef": ("", "typedef decltype(s + 0.5f) T; T x = 7; o[0] = x / 2;", [3.5]),
    "alias of the program": (
        "using T = decltype((short)1);",
        "T x = n + 70000; o[0] = x;",
        [4467],
    ),
    "conversions": (
        "",
        "o[0] = (decltype(s))(n + 70000); o[1] = decltype(c)(n + 300); o[2] = decltype(s){7};",
        [4467, 47, 7],
    ),
    "sizeof": ("", "o[0] = sizeof(decltype(s)); o[1] = sizeof(decltype(p));", [2, 12]),
    "template argument": ("", "o[0] = same<decltype(s)>(n + 70000);", [4467]),
    "trait": ("", "o[0] = std::is_same<decltype(s), short>::value;", [1]),
    "parameter": (
        "__device__ int g(short v, decltype(v) w) { return w; }",
        "o[0] = g(1, n + 70000);",
        [4467],
    ),
    "reference parameter": (
        "__device__ void g(short* v, decltype(v[0]) w) { w = 70; }",
        "g(a, a[1]); o[0] = a[1];",
        [70],
    ),
    "result": (
        "__device__ decltype((short)1) g(int v) { return v; }",
        "o[0] = g(n + 70000);",
        [4467],
    ),
    "members": (
        "struct Q { short v; decltype(v) w; decltype(v + 0.5f) g; };",
        "Q x{1, (short)(n + 70000), 7}; o[0] = x.w; o[1] = x.g / 2;",
        [4467, 3.5],
    ),
    "member function": (
        "struct Q { short v; __device__ int f(int i) { decltype(v) w = i; return w; } };",
        "Q x{1}; o[0] = x.f(n + 70000);",
        [4467],
    ),
    "template": (
        "template <typename A, typename B> __device__ float g(A x, B y) "
        "{ decltype(x > 0 ? x : y) r = 7; return r / 2; }",
        "o[0] = g(s, 2); o[1] = g(s, 2.5f);",
        [3, 3.5],
    ),
    "template with a pointer": (
        "template <typename A> __device__ void g(A* v) { decltype(v[0]) x = v[1]; x = 70; }",
        "g(a); o[0] = a[1];",
        [70],
    ),
    "scopes": (
        "",
        "{ float s = 1; decltype(s) x = 7; o[0] = x / 2; } decltype(s) y = n + 70000; o[1] = y;",
        [3.5, 4467],
    ),
    "enumerators": (
        "",
        "decltype(high) x = low; decltype(high + 1) y = n + 70000; o[0] = x; o[1] = y;",
        [0, 70003],
    ),
    "swap macro": (
        "#define SWAP(x, y) { __typeof__(x) held = x; x = y; y = held; }",
        "SWAP(a[0], a[1]) o[0] = a[0]; o[1] = a[1];",
        [2, 1],
    ),
}


def results(tmp_path, suffix, body, count, declarations=""):
    path = tmp_path / f"program{suffix}"
    source = PROGRAM.replace("DECLARATIONS", declarations).replace("BODY", body)
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    buffers = {"result": [0.0] * count}
    return host.run_on_host(tmp_path, code + CALLER, buffers)["result"]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_values_have_the_type_of_the_expression(tmp_path, suffix):
    body = "".join(
        f"{{ std::remove_reference_t<decltype({text})> x = 7;"
        f" o[{2 * index}] = sizeof(x); o[{2 * index + 1}] = x / 2; }}\n"
        for index, text in enumerate(TYPES)
    )
    values = results(tmp_path, suffix, body, 2 * len(TYPES))
    found = {
        text: (values[2 * index], values[2 * index + 1] == 3.5)
        for index, text in enumerate(TYPES)
    }
    assert found == TYPES


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("declaration", REFERENCES)
def test_an_lvalue_gives_a_reference(tmp_path, suffix, declaration):
    body = f"{declaration} x = 70; o[0] = {REFERENCES[declaration]};"
    assert results(tmp_path, suffix, body, 1) == [70]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("declaration", OBJECTS)
def test_a_value_or_name_gives_no_reference(tmp_path, suffix, declaration):
    body = f"{declaration} o[0] = x; x = n + 70000; o[1] = x; o[2] = s;"
    assert results(tmp_path, suffix, body, 3) == [3, 4467, 3]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("place", PLACES)
def test_every_place_for_a_type_takes_it(tmp_path, suffix, place):
    declarations, body, expected = PLACES[place]
    assert results(tmp_path, suffix, body, len(expected), declarations) == expected


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_unknown_type_is_refused(tmp_path, suffix):
    body = "decltype(unknown(s)) x = s; o[0] = x;"
    with pytest.raises(
        ImportRefused, match="the type of the expression cannot be told"
    ):
        results(tmp_path, suffix, body, 1)


def test_typeof_in_opencl_is_no_reference(tmp_path):
    path = tmp_path / "program.cl"
    path.write_text(
        "__kernel void k(__global int* a) { typeof(a[0]) x = a[1]; x = 70; a[2] = x; }",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opencl", format_output=False)
    assert "int x = a[1];" in code
    assert "a[1] = 70" not in code
