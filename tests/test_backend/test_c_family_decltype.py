"""The types that ``decltype(x)`` and ``__typeof__(x)`` name in CUDA and HIP programs (C++17 [dcl.type.decltype]).

The expected sizes and values are those of the same C++ program compiled with GCC.
"""

import pytest

import crosstl
from crosstl.backend.CUDA.overload_ranks import OverloadRanks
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
constexpr int limit = 3;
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
    "std::ldexp(f, 2)": (4, True),
    "std::ldexp(1.5, 2)": (8, True),
    "std::scalbn(f, n)": (4, True),
    "std::pow(f, 2)": (8, True),
    "std::pow(f, f)": (4, True),
    "std::fmax(f, n)": (8, True),
    "std::ilogb(f)": (4, False),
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
    "short& r = s; decltype(r++) x = s;",
    "short& r = s; decltype((r++)) x = s;",
    "short& r = s; decltype((t ? r : (short)3)) x = s;",
    "short& r = s; decltype((n, r--)) x = s;",
    "const short& r = s; decltype(same(r)) x = s;",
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
    "trait and aliases": (
        "using Short = short; typedef short* Address; struct Own { using Value = short; Value v; };",
        "using T = short; using R = short&; o[0] = std::is_same<decltype(s), T>::value;"
        " o[1] = std::is_same<decltype((s)), R>::value; o[2] = std::is_same<decltype(s), Short>::value;"
        " o[3] = std::is_same<decltype(&s), Address>::value; o[4] = std::is_same<Own::Value, short>::value;"
        " { using T = int; o[5] = std::is_same<decltype(s), T>::value; o[6] = std::is_same<const T&, int const&>::value; }",
        [1, 1, 1, 1, 1, 0, 1],
    ),
    "trait and auto": (
        "",
        "auto x = z; auto& y = z; const auto v = s; auto w = &s; const auto* i = &s; auto&& j = s;"
        " o[0] = std::is_same<decltype(x), short>::value; o[1] = std::is_same<decltype(y), const short&>::value;"
        " o[2] = std::is_same<decltype(v), const short>::value; o[3] = std::is_same<decltype(w), short*>::value;"
        " o[4] = std::is_same<decltype(i), const short*>::value; o[5] = std::is_same<decltype(j), short&>::value;",
        [1, 1, 1, 1, 1, 1],
    ),
    "trait in a template": (
        """
template <typename T> __device__ int kind(T x) {
  using V = std::remove_reference_t<decltype((x))>;
  if constexpr (std::is_same_v<decltype(x), float>) { return 1; }
  else if constexpr (std::is_same<decltype((x)), short&>::value) { return 2 + 10 * std::is_same<V, short>::value; }
  else { return 3 + 10 * std::is_same<V, short>::value; }
}
""",
        "o[0] = kind(f); o[1] = kind(s); o[2] = kind(n);",
        [1, 12, 3],
    ),
    "spellings of one type": (
        "",
        "o[0] = std::is_same<unsigned, unsigned int>::value; o[1] = std::is_same<long long int, long long>::value;"
        " o[2] = std::is_same<char, signed char>::value; o[3] = std::is_same<short*, const short*>::value;",
        [1, 1, 0, 0],
    ),
    "scopes after a block": (
        "",
        "{ short n = 2; o[0] = sizeof(decltype(n)); } o[1] = sizeof(decltype(n));",
        [2, 4],
    ),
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


# Which type ``decltype`` of each expression is, and one that it is not ([dcl.type.decltype], [expr.cond]).
NAMED = {
    "s": ("short", "short&"),
    "(s)": ("short&", "short"),
    "((s))": ("short&", "const short&"),
    "r": ("short&", "short"),
    "(r)": ("short&", "short"),
    "r++": ("short", "short&"),
    "(r++)": ("short", "short&"),
    "++r": ("short&", "short"),
    "+r": ("int", "short"),
    "z": ("const short", "short"),
    "(z)": ("short const&", "short&"),
    "q": ("short*", "const short*"),
    "(q)": ("short*&", "short*"),
    "*q": ("short&", "short"),
    "&z": ("const short*", "short*"),
    "q + 1": ("short*", "short*&"),
    "a[0]": ("short&", "short"),
    "p.n": ("short", "short&"),
    "(p.n)": ("short&", "short"),
    "(fixed.n)": ("const short&", "short&"),
    "fixed.n": ("short", "const short"),
    "fixed.b[0]": ("const short&", "short&"),
    "Pair{}.n": ("short", "short&&"),
    "(Pair{}.n)": ("short&&", "short"),
    "p.first()": ("short&", "short"),
    "p.last()": ("short", "short&"),
    "t ? r : s": ("short&", "short"),
    "t ? r : (short)3": ("short", "short&"),
    "t ? s : z": ("const short&", "short&"),
    "t ? s : n": ("int", "int&"),
    "(n, r)": ("short&", "short"),
    "std::move(s)": ("short&&", "short&"),
    "static_cast<short&&>(s)": ("short&&", "short&"),
    "static_cast<short&>(s)": ("short&", "short&&"),
    "limit": ("const int", "int"),
    "(limit)": ("const int&", "const int"),
    "std::isnan(f)": ("bool", "int"),
    "std::ldexp(f, 2)": ("float", "double"),
    "std::ldexp(n, 2)": ("double", "float"),
}
# What other traits say about types with references and qualifiers ([meta.unary]).
TRAITS = {
    "std::is_integral<decltype(s)>::value": 1,
    "std::is_integral<decltype((s))>::value": 0,
    "std::is_const<decltype(z)>::value": 1,
    "std::is_const<decltype((z))>::value": 0,
    "std::is_const<const short*>::value": 0,
    "std::is_const<short* const>::value": 1,
    "std::is_pointer<short* const>::value": 1,
    "std::is_pointer<decltype((q))>::value": 0,
    "std::is_same<std::remove_reference_t<decltype((z))>, const short>::value": 1,
    "std::is_same<std::remove_const_t<const short*>, const short*>::value": 1,
    "std::is_same<std::remove_const_t<short* const>, short*>::value": 1,
    "std::is_same<std::remove_const_t<const short&>, const short&>::value": 1,
    "std::is_same<std::remove_pointer_t<short* const>, short>::value": 1,
    "std::is_same<std::decay_t<decltype((z))>, short>::value": 1,
    "std::is_same<short const, const short>::value": 1,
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


NAMES = "short& r = s; const Pair fixed{1, 2.5f, {4, 5}};"


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_trait_sees_the_value_category(tmp_path, suffix):
    checks = [
        f"std::is_same<decltype({text}), {kind}>::value"
        for text, kinds in NAMED.items()
        for kind in kinds
    ]
    body = NAMES + "".join(f" o[{i}] = {check};" for i, check in enumerate(checks))
    answers = results(tmp_path, suffix, body, len(checks))
    assert dict(zip(checks, answers)) == {
        check: 1 - i % 2 for i, check in enumerate(checks)
    }


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_traits_know_references_and_qualifiers(tmp_path, suffix):
    body = "".join(f" o[{i}] = {check};" for i, check in enumerate(TRAITS))
    answers = results(tmp_path, suffix, body, len(TRAITS))
    assert dict(zip(TRAITS, answers)) == TRAITS


POINTERS = (
    "bool c = n > 0; short v = 4; const short fixed = 5; const short* p = &v; short* q = &v; "
    "short* const top = &v; const short* const both = &v; volatile short* w = &v; short** pp = &q; "
    "const short** cpp = &p; const short* const* deep = &p; void* any = &v; const void* some = &v; short row[2] = {1, 2}; "
    "const short last[3] = {1, 2, 3}; "
)
# The types that GCC and Clang give to conditional expressions.
CHOSEN = {
    "c ? p : q": "const short*",
    "c ? q : p": "const short*",
    "true ? p : q": "const short*",
    "false ? q : p": "const short*",
    "c ? top : q": "short* const&",
    "c ? q : top": "short* const&",
    "c ? both : p": "const short* const&",
    "c ? p : both": "const short* const&",
    "c ? top : p": "const short*",
    "c ? p : top": "const short*",
    "c ? p : w": "const volatile short*",
    "c ? both : w": "const volatile short*",
    "c ? q : &v": "short*",
    "c ? &fixed : q": "const short*",
    "c ? q + 1 : p": "const short*",
    "c ? pp : deep": "const short* const*",
    "c ? deep : pp": "const short* const*",
    "c ? cpp : deep": "const short* const*",
    "c ? pp : pp + 1": "short**",
    "c ? any : p": "const void*",
    "c ? w : any": "volatile void*",
    "c ? some : any": "const void*",
    "c ? pp : any": "void*",
    "c ? nullptr : top": "short*",
    "c ? p : 0": "const short*",
    "c ? row : q": "short*",
    "c ? q : last": "const short*",
    "c ? row : last": "const short*",
    "c ? v : fixed": "const short&",
    "c ? std::move(q) : top": "short*",
}
KINDS = (
    *("short*", "const short*", "short*&", "const short*&", "short* const&"),
    *("const short* const&", "volatile short*", "const volatile short*", "void*"),
    *("const void*", "volatile void*", "short", "short&", "const short&"),
    *("const short* const*", "const short**", "short**"),
)
LONGS = "long a = 1; long long b = 2; unsigned long x = 3; unsigned long long y = 4; int i = 5; unsigned u = 6; "
# On 64-bit Linux ``int64_t`` is ``long``.
WIDE = {
    "a + i": "long",
    "a + u": "long",
    "a + b": "long long",
    "x + a": "unsigned long",
    "x + b": "unsigned long long",
    "x + y": "unsigned long long",
    "b + u": "long long",
    "a << b": "long",
    "-a": "long",
    "t ? a : b": "long long",
    "t ? i : a": "long",
    "1L": "long",
    "1LL": "long long",
    "1ul": "unsigned long",
    "1uLL": "unsigned long long",
    "2147483648": "long",
    "0xFFFFFFFFFFFFFFFF": "unsigned long",
    "sizeof(i)": "unsigned long",
    "(int64_t)i": "long",
    "size_t(i) + 1": "unsigned long",
    "ptrdiff_t(i) * 2": "long",
    "&a - &a": "long",
}
WIDE_KINDS = ("long", "long long", "unsigned long", "unsigned long long")
WIDE_TRAITS = {
    "std::is_same<long, long long>::value": 0,
    "std::is_same<unsigned long, unsigned long long>::value": 0,
    "std::is_same_v<const long*, const long long*>": 0,
    "std::is_same_v<long int, signed long>": 1,
    "std::is_same_v<long long int, long long>": 1,
    "std::is_same_v<int64_t, long>": 1,
    "std::is_same_v<int64_t, long long>": 0,
    "std::is_same_v<std::size_t, unsigned long>": 1,
    "std::is_same_v<ptrdiff_t, long>": 1,
    "std::is_same_v<char, signed char>": 0,
    "std::is_same_v<std::make_unsigned_t<long long>, unsigned long long>": 1,
    "std::is_same_v<std::make_unsigned_t<long>, unsigned long long>": 0,
    "std::is_same_v<std::make_signed_t<unsigned long>, long>": 1,
    "std::is_integral_v<ptrdiff_t>": 1,
    "std::is_signed_v<unsigned long long>": 0,
}
SAME = (
    "template <typename T> __device__ int f(T x) { return std::is_same<T, long long>::value; } "
    "template <typename T> __device__ int g(T x) { if constexpr (std::is_same_v<T, long>) return 1; "
    "else if constexpr (std::is_same_v<T, long long>) return 2; else return 3; } "
    "template <typename T> struct Kind { static constexpr int v = 0; }; "
    "template <> struct Kind<long> { static constexpr int v = 1; }; "
    "template <> struct Kind<long long> { static constexpr int v = 2; }; "
)
COPIES = {
    "f(a)": 0,
    "f(b)": 1,
    "f(a + b)": 1,
    "f<long>(i)": 0,
    "f<long long>(i)": 1,
    "g(1L)": 1,
    "g(1LL)": 2,
    "g(x)": 3,
    "Kind<long>::v": 1,
    "Kind<long long>::v": 2,
    "Kind<int64_t>::v": 1,
    "Kind<int>::v": 0,
}


def types_of(tmp_path, suffix, declarations, expressions, kinds):
    """Which of ``kinds`` each of ``expressions`` has, by what ``std::is_same`` says about all pairs."""
    pairs = [(text, kind) for text in expressions for kind in kinds]
    checks = "".join(
        f" o[{i}] = std::is_same<decltype({text}), {kind}>::value;"
        for i, (text, kind) in enumerate(pairs)
    )
    body = f"{{ {declarations} {checks} }}"
    found = {}
    for (text, kind), answer in zip(pairs, results(tmp_path, suffix, body, len(pairs))):
        if answer:
            found.setdefault(text, []).append(kind)
    return found


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_choice_of_pointers_has_their_common_type(tmp_path, suffix):
    found = types_of(tmp_path, suffix, POINTERS, CHOSEN, KINDS)
    assert found == {text: [kind] for text, kind in CHOSEN.items()}


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
    "text", ["c ? both : q", "c ? top : both", "c ? pp : cpp", "c ? cpp : pp"]
)
def test_a_choice_that_compilers_read_differently_is_refused(tmp_path, suffix, text):
    body = f"{{ {POINTERS} decltype({text}) r = {text}; o[0] = r != nullptr; }}"
    with pytest.raises(
        ImportRefused, match="the type of the expression cannot be told"
    ):
        results(tmp_path, suffix, body, 1)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_long_and_long_long_are_two_types(tmp_path, suffix):
    found = types_of(tmp_path, suffix, LONGS, WIDE, WIDE_KINDS)
    assert found == {text: [kind] for text, kind in WIDE.items()}


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
    "cases, declarations",
    [(WIDE_TRAITS, ""), (COPIES, SAME)],
    ids=["traits", "templates"],
)
def test_traits_and_templates_tell_them_apart(tmp_path, suffix, cases, declarations):
    checks = "".join(f" o[{i}] = {text};" for i, text in enumerate(cases))
    body = f"{{ {LONGS} {checks} }}"
    answers = results(tmp_path, suffix, body, len(cases), declarations)
    assert dict(zip(cases, answers)) == cases


# NVCC and Clang disagree on the type of ``true ? p : q`` for a ``short**`` and a ``const short**``.
JOINED = "decltype(true ? p : q)"
IS_JOINED = f"std::is_same_v<{JOINED}, const short* const*>"
# Places for a type in a kernel. They have a known type where ``q`` is a ``const short* const*``.
KERNEL_PLACES = {
    "is_same": f"o[0] = std::is_same<{JOINED}, const short* const*>::value;",
    "the second argument": (
        f"o[0] = std::is_same<const short* const*, {JOINED}>::value;"
    ),
    "is_same_v": f"o[0] = {IS_JOINED};",
    "cuda::std": f"o[0] = cuda::{IS_JOINED};",
    "an object of a trait": f"o[0] = std::is_same<{JOINED}, const short* const*>{{}};",
    "a nested trait": (
        f"o[0] = std::is_same_v<std::remove_cv_t<{JOINED}>, const short* const*>;"
    ),
    "is_pointer": f"o[0] = std::is_pointer_v<{JOINED}>;",
    "is_const": f"o[0] = std::is_const_v<std::remove_pointer_t<{JOINED}>>;",
    "conditional": (
        f"o[0] = std::is_same_v<std::conditional_t<true, {JOINED}, int>, const short* const*>;"
    ),
    "a condition": f"if ({IS_JOINED}) o[0] = 1; else o[0] = 2;",
    "if constexpr": f"if constexpr ({IS_JOINED}) o[0] = 1; else o[0] = 2;",
    "a constant": f"constexpr bool b = {IS_JOINED}; o[0] = b;",
    "an argument": f"o[0] = twice({IS_JOINED}) - 1;",
    "a template argument": f"o[0] = pick<{IS_JOINED}>();",
    "a lambda": f"auto f = [&]() {{ return {IS_JOINED}; }}; o[0] = f();",
    "a type argument": f"o[0] = size<{JOINED}>() / 8;",
    "sizeof": f"o[0] = sizeof(std::remove_pointer_t<{JOINED}>) / 8;",
    "a cast": f"o[0] = ({JOINED})p == nullptr;",
    "static_cast": f"o[0] = static_cast<{JOINED}>(p) == nullptr;",
    "a variable": f"{JOINED} r = nullptr; o[0] = r == nullptr;",
    "an alias in a trait": (
        f"using T = {JOINED}; o[0] = std::is_same_v<T, const short* const*>;"
    ),
    "an alias of an alias": (
        f"using T = {JOINED}; using U = T; o[0] = std::is_same_v<U, const short* const*>;"
    ),
    "an alias of a variable": (
        f"using T = {JOINED}; T r = nullptr; o[0] = r == nullptr;"
    ),
}
# The same in declarations of the program.
PROGRAM_PLACES = {
    "a function": (
        f"__device__ int g(short** p, const short** q) {{ return {IS_JOINED}; }}"
    ),
    "a result": (
        f"extern short** p; extern const short** q; __device__ {JOINED} make() {{ return nullptr; }} "
        "__device__ int g(short**, const short**) { return make() == nullptr; }"
    ),
    "a parameter": (
        f"extern short** p; extern const short** q; __device__ int h({JOINED} r) {{ return r == nullptr; }} "
        "__device__ int g(short**, const short**) { return h(nullptr); }"
    ),
    "a member function": (
        f"struct S {{ int v; static __device__ int f(short** p, const short** q) {{ return {IS_JOINED}; }} }}; "
        "__device__ int g(short** p, const short** q) { return S::f(p, q); }"
    ),
    "an alias": (
        f"extern short** p; extern const short** q; using T = {JOINED}; "
        "__device__ int g(short**, const short**) { return std::is_same_v<T, const short* const*>; }"
    ),
    "a constant of the program": (
        f"extern short** p; extern const short** q; constexpr bool B = {IS_JOINED}; "
        "__device__ int g(short**, const short**) { return B; }"
    ),
}
HELPERS = """#include <type_traits>
template <class T> __device__ int size() { return sizeof(T); }
template <bool B> __device__ int pick() { return B ? 1 : 2; }
__device__ int twice(int a) { return 2 * a; }
"""


def source_of(place, joined="const short**"):
    if place in KERNEL_PLACES:
        declarations, body = "", KERNEL_PLACES[place]
    else:
        declarations = PROGRAM_PLACES[place].replace("const short** q", f"{joined} q")
        body = "o[0] = g(p, q);"
    return (
        f'{HELPERS}{declarations}\nextern "C" __global__ void k(int* o) {{ '
        f"short** p = nullptr; {joined} q = nullptr; {body} }}"
    )


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("backend", ["cgl", "cuda"])
@pytest.mark.parametrize("place", [*KERNEL_PLACES, *PROGRAM_PLACES])
def test_an_unknown_type_is_refused_everywhere(tmp_path, suffix, backend, place):
    path = tmp_path / f"program{suffix}"
    path.write_text(source_of(place), encoding="utf-8")
    with pytest.raises(
        ImportRefused, match="the type of the expression cannot be told"
    ):
        crosstl.translate(str(path), backend=backend, format_output=False)


def test_an_unknown_type_is_refused_in_opencl(tmp_path):
    path = tmp_path / "program.cl"
    path.write_text(
        "int f(int a) { typeof(unknown(a)) x = 3; return x; } __kernel void k(__global int* o) { o[0] = f(1); }",
        encoding="utf-8",
    )
    with pytest.raises(
        ImportRefused, match="the type of the expression cannot be told"
    ):
        crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("place", [*KERNEL_PLACES, *PROGRAM_PLACES])
def test_a_known_type_is_not_refused(tmp_path, suffix, place):
    path = tmp_path / f"program{suffix}"
    path.write_text(source_of(place, "const short* const*"), encoding="utf-8")
    code = crosstl.translate(str(path), backend="cgl", format_output=False)
    assert "decltype" not in code and "std_" not in code


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
    "declarations, body",
    [
        ("int main() { decltype(open_file()) f = open_file(); return 0; }", ""),
        ("struct Host { decltype(open_file()) f; };", ""),
        (
            "struct Timer { int v; int now() { decltype(tick()) t = tick(); return 1; } };",
            "",
        ),
        (
            "template <class A> __device__ int f(A a) { return sizeof(decltype(unknown(a))); }",
            "",
        ),
        ("", "{ using T = decltype(unknown(1)); } "),
        (
            "",
            "{ using T = decltype(unknown(1)); } { using T = int; T x = 3; o[0] = x; } ",
        ),
        ("", "{ using T = decltype(unknown(1)); } int T = 4; o[0] = T < 5; "),
    ],
    ids=[
        "a host function",
        "a host structure",
        "a host member function",
        "an unused template",
        "an unused alias",
        "an alias of another scope",
        "a variable with the name of an alias",
    ],
)
def test_an_unknown_type_that_no_kernel_uses_is_not_refused(
    tmp_path, suffix, declarations, body
):
    path = tmp_path / f"program{suffix}"
    path.write_text(
        f'{declarations}\nextern "C" __global__ void k(int* o) {{ {body}o[1] = 1; }}',
        encoding="utf-8",
    )
    assert "o[1] = 1;" in crosstl.translate(
        str(path), backend="cgl", format_output=False
    )


# A function body with a type that cannot be told, and a structure and a function that have it.
UNKNOWN_BODY = (
    f"{{ short** p = nullptr; const short** q = nullptr; {JOINED} ptr = nullptr; ptr = nullptr; "
    "return x + (ptr != nullptr); }"
)
HOST = f"struct Host {{ int v; int operator+(int x) const {UNKNOWN_BODY} int read(int x) const {UNKNOWN_BODY} }};"
DEVICE = HOST.replace("int operator", "__device__ int operator").replace(
    "int read", "__device__ int read"
)
READ = f"int read(int x) {UNKNOWN_BODY}"
# A structure with a field that has it, and overloads of which the first has the body.
FIELD = "extern short** one; extern const short** two; struct H { decltype(true ? one : two) ptr; int v; }; "


def overloads(qualifiers, taken, other="int x"):
    body = UNKNOWN_BODY.replace("return x +", "return")
    return f"{qualifiers} int pick({taken}) {body} __device__ int pick({other}) {{ return x; }}"


PLAIN = "struct Plain { int v; __device__ int read(int x) const { return v + x; } };"
# Programs whose kernel does not use the type, with what it stores.
UNUSED = {
    "an operator": (HOST, "int gain = 6; o[0] = gain + 1;", 7),
    "a local variable": (HOST, "int read = 7; o[0] = read;", 7),
    "members for the device": (DEVICE, "int read = 6; o[0] = read + 1;", 7),
    "other members": (DEVICE, "Host h; h.v = 6; o[0] = h.v + 1;", 7),
    "a member of another structure": (
        HOST + PLAIN,
        "Plain a; a.v = 3; o[0] = a.read(4);",
        7,
    ),
    "a field": (
        READ + " struct S { int read; };",
        "S s; s.read = 7; o[0] = s.read;",
        7,
    ),
    "a designator": (
        READ + " struct S { int read; };",
        "S s = {.read = 7}; o[0] = s.read;",
        7,
    ),
    "an enumerator": (READ + " enum class E { read = 7 };", "o[0] = (int)E::read;", 7),
    "a parameter": (
        READ + " __device__ int same(int read) { return read; }",
        "o[0] = same(7);",
        7,
    ),
    "a variable of a loop": (
        READ,
        "for (int read = 0; read < 8; ++read) o[0] = read;",
        7,
    ),
    "a variable of a condition": (
        READ,
        "o[0] = 7; if (int read = o[0]) o[0] = read; else o[0] = read + 1;",
        7,
    ),
    "an overload for the host": (
        READ.replace("int x", "int x, int y")
        + " __device__ int read(int x) { return x; }",
        "o[0] = read(7);",
        7,
    ),
    "a free operator": (
        "struct H { int v; }; " + READ.replace("read(", "operator+(H h, "),
        "o[0] = 6; o[0] = o[0] + 1;",
        7,
    ),
    "a function that the host calls": (
        READ + " int main() { return read(1); }",
        "o[0] = 7;",
        7,
    ),
    "a field of a structure for the host": (
        "struct H { decltype(open_file()) r; int v; };",
        "int H = 7; o[0] = H;",
        7,
    ),
    "an overload for the host with a worse conversion": (
        overloads("__host__ constexpr", "long x"),
        "o[0] = pick(7);",
        7,
    ),
    "an overload for the host with a better conversion": (
        overloads("__host__ constexpr", "int x", "long x").replace("pick", "take"),
        "o[0] = take(7);",
        7,
    ),
    "an overload that takes no null pointer": (
        overloads("constexpr", "bool z", "int* z").replace("return x;", "return 7;"),
        "o[0] = pick(nullptr);",
        7,
    ),
    "an overload for the promoted value of an enumerator": (
        "enum E : unsigned char { A = 7 };"
        + overloads("constexpr", "int z", "unsigned char x"),
        "o[0] = pick(A);",
        7,
    ),
    "a constant overload with the same parameters": (
        overloads("constexpr", "int x"),
        "o[0] = pick(7);",
        7,
    ),
    "a constant overload that needs a conversion": (
        overloads("constexpr", "long x"),
        "o[0] = pick(7);",
        7,
    ),
    "a constant overload that needs a conversion and no promotion": (
        overloads("constexpr", "long x"),
        "short x = 7; o[0] = pick(x);",
        7,
    ),
    "a constant overload for the second argument": (
        overloads("constexpr", "int x, long y", "int x, int y"),
        "o[0] = pick(7, 1);",
        7,
    ),
    "a constant overload for a structure": (
        "struct V { int v; }; " + overloads("constexpr", "V x"),
        "o[0] = pick(7);",
        7,
    ),
    "a constant overload for a pointer to a constant": (
        overloads("constexpr", "const float* x", "float* x").replace(
            "return x;", "return x[0];"
        ),
        "o[0] = 7; o[0] = pick(o);",
        7,
    ),
    "an overload for a variable of an inner block": (
        overloads("constexpr", "long x"),
        "long x = 1; { int x = 7; o[0] = pick(x); }",
        7,
    ),
    "an overload for a local alias": (
        "using I = long; " + overloads("constexpr", "long x"),
        "using I = int; I x = 7; auto y = x; o[0] = pick(y);",
        7,
    ),
    "a function that such an overload calls": (
        f"constexpr {READ} constexpr int pick(long x) {{ return read(1); }} __device__ int pick(int x) {{ return x; }}",
        "o[0] = pick(7);",
        7,
    ),
    "a local alias": (FIELD, "using H = int; H x = 7; o[0] = x;", 7),
    "a local typedef": (FIELD, "typedef int H; H x = 7; o[0] = x;", 7),
    "a local alias in a cast": (FIELD, "using H = int; o[0] = (H)7.5f;", 7),
    "a local alias in an inner block": (
        FIELD,
        "using H = int; if (o != nullptr) { H x[2] = {7, 1}; o[0] = x[0]; }",
        7,
    ),
    "a local alias of a local alias": (
        FIELD,
        "using A = int; using H = A; using B = H; const B x = 7; o[0] = x;",
        7,
    ),
    "a local structure": (FIELD, "struct H { int a; }; H x; x.a = 7; o[0] = x.a;", 7),
    "a local enumeration": (FIELD, "enum H { A = 7 }; H x = A; o[0] = x;", 7),
    "an alias in a structure": (
        FIELD + "struct S { using H = int; H v; };",
        "S x; x.v = 7; o[0] = x.v;",
        7,
    ),
    "an alias in a base structure": (
        FIELD
        + "struct S { using T = H; int v; }; struct B { using T = int; }; struct D : B { T v; };",
        "D d; d.v = 7; o[0] = d.v;",
        7,
    ),
    "a local alias that nothing uses": (FIELD, "using T = H; o[0] = 7;", 7),
}
# Kernels that use it.
USED = {
    "an operator": (DEVICE, "Host h; h.v = 6; o[0] = h + 1;"),
    "a member function": (DEVICE, "Host h; h.v = 6; o[0] = h.read(1);"),
    "a member function without a qualifier": (
        HOST,
        "Host h; h.v = 6; o[0] = h.read(1);",
    ),
    "a pointer": (
        DEVICE,
        "Host h; Host* a = &h; h.v = 6; int read = 1; o[0] = a->read(read);",
    ),
    "a member function of a member function": (
        DEVICE.replace("};", " __device__ int two() const { return *this + 2; } };"),
        "Host h; h.v = 6; o[0] = h.two();",
    ),
    "a conversion": (
        f"struct H {{ int v; __device__ operator int() const {{ int x = v; {UNKNOWN_BODY[1:]} }};",
        "H h; h.v = 7; int x = h; o[0] = x;",
    ),
    "a constructor": (
        f"struct H {{ int v; __device__ H(int x) {UNKNOWN_BODY.replace('return', 'v =')} }};",
        "H h(7); o[0] = h.v;",
    ),
    "a static function": (
        f"struct H {{ int v; static __device__ {READ} }};",
        "o[0] = H::read(7);",
    ),
    "a call after a block": (
        f"constexpr {READ}",
        "{ int read = 3; o[0] = read; } o[0] = read(7);",
    ),
    "a call in the other branch": (
        f"constexpr {READ}",
        "if (o[1]) { int read = 3; o[0] = read; } else { o[0] = read(7); }",
    ),
    "a call before the variable": (
        f"constexpr {READ}",
        "o[0] = read(7); int read = 3; o[1] = read;",
    ),
    "a definition after its declaration": (
        f"__device__ int read(int x); {READ}",
        "o[0] = read(7);",
    ),
    "a field of a field": (
        f"extern short** p; extern const short** q; struct H {{ {JOINED} r; int v; }}; "
        "struct S { H h; }; using T = S;",
        "T s; s.h.v = 7; o[0] = s.h.v;",
    ),
    "a constant function": (f"constexpr {READ}", "o[0] = read(7);"),
    "a constant function for the host and the device": (
        overloads("__host__ __device__ constexpr", "int x", "long x"),
        "o[0] = pick(7);",
    ),
    "a constant overload with a better conversion": (
        overloads("constexpr", "int x", "long x"),
        "o[0] = pick(7);",
    ),
    "a constant overload in one of two calls": (
        overloads("constexpr", "long x"),
        "o[0] = pick(7); o[1] = pick(7L);",
    ),
    "a constant overload for a variable of an inner block": (
        overloads("constexpr", "long x"),
        "int a = 1; { long a = 7; o[0] = pick(a); }",
    ),
    "a constant overload for a constant object": (
        "struct V { int v; }; "
        + overloads("constexpr", "const V& z, int x", "V& z, int x"),
        "const V a = {1}; o[0] = pick(a, 7);",
    ),
    "a function that a local variable hides": (
        f"constexpr {READ}",
        "int read = 7; o[0] = ::read(read);",
    ),
    "a function with the name of a field": (
        f"constexpr {READ}",
        "struct S { int read; }; S s; s.read = 7; o[0] = read(s.read);",
    ),
    "a structure": (FIELD, "H x; x.v = 7; o[0] = x.v;"),
    "a structure before a local alias": (
        FIELD,
        "H x; x.v = 7; using H = int; H y = 1; o[0] = x.v + y;",
    ),
    "a structure after a local alias": (
        FIELD,
        "{ using H = int; H y = 1; o[1] = y; } H x; x.v = 7; o[0] = x.v;",
    ),
    "a structure in the other branch": (
        FIELD,
        "if (o[1]) { using H = int; H y = 1; o[0] = y; } else { H x; x.v = 7; o[0] = x.v; }",
    ),
    "a local alias of the structure": (
        FIELD,
        "using A = H; using B = A; B x; x.v = 7; o[0] = x.v;",
    ),
    "an alias of the structure behind a local alias": (
        FIELD + "using T = H;",
        "using H = int; T x; x.v = 7; o[0] = x.v;",
    ),
    "a structure with the name of its variable": (FIELD, "H H; H.v = 7; o[0] = H.v;"),
}


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("case", UNUSED)
def test_what_no_kernel_uses_changes_nothing(tmp_path, suffix, case):
    declarations, body, expected = UNUSED[case]
    assert results(tmp_path, suffix, body, 1, declarations) == [expected]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("case", USED)
def test_what_a_kernel_uses_is_refused(tmp_path, suffix, case):
    declarations, body = USED[case]
    path = tmp_path / f"program{suffix}"
    path.write_text(
        f'{declarations}\nextern "C" __global__ void k(int* o) {{ {body} }}',
        encoding="utf-8",
    )
    with pytest.raises(
        ImportRefused, match="the type of the expression cannot be told"
    ):
        crosstl.translate(str(path), backend="cuda", format_output=False)


# The parameters of overloads, a call of them, and the number of the one that Clang takes.
CHOICES = [
    ("int x|long x|float x", "s", 0),
    ("int x|double x", "f", 1),
    ("long x|double x|unsigned char x", "2L", 0),
    ("bool x|int x", "n < 2", 0),
    ("char x|int x", "'a'", 0),
    ("char x|int x", "'a' + 1", 1),
    ("E x|int x|long x", "A", 0),
    ("long x|int x", "A", 1),
    ("int x|const V& x", "v", 1),
    ("V& x|const V& x", "w", 1),
    ("int& x|long x", "7", 1),
    ("long& x|int x", "n", 1),
    ("int* x|const void* x", "o", 0),
    ("const int* x|bool x", "o", 0),
    ("long x|const int* x", "&n", 1),
    ("unsigned x|int x", "sizeof(int) > 1 ? 1u : 2u", 0),
    ("int x, float y|int x, int y", "s, c", 1),
    ("int x, int y = 1|float x", "f", 1),
    ("long long x|int x", "(long long)n", 0),
    ("const long& x|const int& x", "n * 2", 1),
    ("int& x|const int& x", "n", 0),
    ("const int& x|int&& x", "n + 1", 1),
    ("const int& x|int&& x", "n", 0),
    # ``nullptr`` becomes a pointer, but no number and no ``bool``.
    ("bool x|int* x", "nullptr", 1),
    ("int x|const void* x", "nullptr", 1),
    ("U x|long x|const V* x", "nullptr", 2),
    ("bool x|int* const& x", "nullptr", 1),
    ("int*& x|const int* x", "nullptr", 1),
    ("bool x|int* x", "null", 1),
    ("const V& x|int* x", "nullptr", 1),
    ("bool x|int* x", "(int*)nullptr", 1),
    ("bool x|int* x", "s ? nullptr : o", 1),
    ("int* x|std::nullptr_t x", "nullptr", 1),
    ("int* x|int x", "0", 1),
    ("int* x|bool x", "n", 1),
    # ``T&&`` takes a value, and nothing of the type ``T`` that has a name.
    ("int* x|std::nullptr_t&& x", "nullptr", 1),
    ("int* x|std::nullptr_t&& x", "null", 0),
    ("int* x|std::nullptr_t&& x", "(null)", 0),
    ("int* x|std::nullptr_t&& x", "none", 0),
    ("int* x|const std::nullptr_t&& x", "nullptr", 1),
    ("int* x|const std::nullptr_t&& x", "null", 0),
    ("int* x|const std::nullptr_t&& x", "none", 0),
    ("int* x|std::nullptr_t& x", "nullptr", 0),
    ("int* x|std::nullptr_t& x", "null", 1),
    ("int* x|std::nullptr_t& x", "none", 0),
    ("int* x|const std::nullptr_t& x", "null", 1),
    ("std::nullptr_t& x|std::nullptr_t&& x", "nullptr", 1),
    ("std::nullptr_t& x|std::nullptr_t&& x", "null", 0),
    ("const std::nullptr_t& x|std::nullptr_t&& x", "nullptr", 1),
    ("const std::nullptr_t& x|std::nullptr_t&& x", "null", 0),
    ("const std::nullptr_t& x|std::nullptr_t& x", "null", 1),
    ("bool x|int*&& x", "null", 1),
    ("bool x|int*&& x", "nullptr", 1),
    ("long x|const int&& x", "n", 0),
    ("long x|const int&& x", "n + 1", 1),
    ("long x|const int&& x", "7", 1),
    ("const int& x|const int&& x", "n", 0),
    ("const int& x|const int&& x", "n + 1", 1),
    ("bool x|int* const&& x", "o", 0),
    ("bool x|int* const&& x", "&n", 1),
    ("bool x|int*&& x", "held", 0),
    ("bool x|int* const& x", "held", 1),
    ("bool x|void*&& x", "o", 1),
    ("int x|const E&& x", "A", 1),
    # A reference to an object keeps each qualifier of it, and one to a value is ``T&&`` or ``const T&``.
    ("int* x|const volatile std::nullptr_t& x", "nullptr", 0),
    ("int* x|const std::nullptr_t& x", "nullptr", 1),
    ("int* x|volatile std::nullptr_t& x", "nullptr", 0),
    ("int* x|const volatile std::nullptr_t&& x", "nullptr", 1),
    ("int* x|const std::nullptr_t& x", "shaky", 0),
    ("int* x|const volatile std::nullptr_t& x", "shaky", 1),
    ("int* x|volatile std::nullptr_t& x", "shaky", 1),
    ("int* x|std::nullptr_t& x", "shaky", 0),
    ("int* x|const volatile std::nullptr_t& x", "null", 1),
    ("long x|const int& x", "loose", 0),
    ("long x|int& x", "loose", 0),
    ("long x|const volatile int& x", "loose", 1),
    ("long x|volatile int& x", "loose", 1),
    ("long x|volatile int& x", "n", 1),
    ("long x|const volatile int& x", "n", 1),
    ("long x|const volatile int& x", "n + 1", 0),
    ("long x|const volatile int& x", "7", 0),
    ("long x|const volatile int&& x", "7", 1),
    ("float x|const volatile long& x", "n", 0),
    ("const volatile int& x|const int& x", "n", 1),
    ("const volatile int& x|volatile int& x", "loose", 1),
    ("long x|int x", "loose", 1),
    ("bool x|int* const& x", "drift", 0),
    ("bool x|int* const volatile& x", "drift", 1),
    ("bool x|int* const& x", "far", 0),
    ("bool x|int*& x", "far", 0),
    ("bool x|const int* const& x", "far", 1),
    ("bool x|int* x", "far", 0),
    ("bool x|const int* x", "far", 1),
    # The fixed type of an enumeration comes before the one that it is promoted to.
    ("int x|unsigned char x", "B", 1),
    ("unsigned char x|int x|unsigned x", "u", 0),
    ("int x|unsigned char x", "C", 1),
    ("int x|const unsigned char& x", "B", 1),
    ("int x|U x", "B", 1),
    ("long x|int x", "B", 1),
    ("unsigned char x|int x", "+B", 1),
    ("unsigned char x|int x", "A", 1),
]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("parameters, arguments, taken", CHOICES)
def test_a_call_uses_the_overload_that_it_means(
    tmp_path, suffix, parameters, arguments, taken
):
    """Each overload but the one that the call means could stop the import."""
    path = tmp_path / f"program{suffix}"
    parameters = parameters.split("|")
    for number, _ in enumerate(parameters):
        bodies = ["{ return 1; }"] * len(parameters)
        bodies[number] = UNKNOWN_BODY.replace("return x +", "return")
        functions = " ".join(
            f"constexpr int pick({given}) {body}"
            for given, body in zip(parameters, bodies)
        )
        path.write_text(
            "struct V { int v; }; enum E { A = 7 }; enum U : unsigned char { B = 7 }; "
            f"using Byte = unsigned char; enum W : Byte {{ C = 7 }}; {functions}\n"
            'extern "C" __global__ void k(int* o) { short s = 1; int n = 1; float f = 1; char c = 1; V v; '
            f"const V w = {{1}}; v.v = 1; U u = B; auto null = nullptr; "
            f"const auto none = nullptr; int* const held = &n; volatile auto shaky = nullptr; "
            f"volatile int loose = 1; int* volatile drift = &n; const int* far = &n; o[0] = pick({arguments}); }}",
            encoding="utf-8",
        )
        if number == taken:
            with pytest.raises(ImportRefused, match="cannot be told"):
                crosstl.translate(str(path), backend="cgl", format_output=False)
        else:
            crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_exact_match_leaves_out_no_overload_that_could_be_one_too(tmp_path, suffix):
    """The type of ``v.v`` does not tell whether ``int&`` can take it."""
    path = tmp_path / f"program{suffix}"
    body = UNKNOWN_BODY.replace("return x +", "return")
    path.write_text(
        f"struct V {{ int v; }}; constexpr int pick(int& x) {body} constexpr int pick(const int& x) {{ return 1; }}\n"
        'extern "C" __global__ void k(int* o) { V v; v.v = 1; o[0] = pick(v.v); }',
        encoding="utf-8",
    )
    with pytest.raises(ImportRefused, match="cannot be told"):
        crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_the_choice_of_overloads_grows_with_the_program(tmp_path, suffix, monkeypatch):
    compared = []
    rank = OverloadRanks.rank
    monkeypatch.setattr(
        OverloadRanks,
        "rank",
        lambda *arguments: compared.append(1) or rank(*arguments),
    )
    counts = []
    for size in (20, 40):
        compared.clear()
        path = tmp_path / f"program{suffix}"
        functions = " ".join(
            f"struct V{n} {{ int v; }}; constexpr int pick(V{n} x) {{ return x.v; }}"
            for n in range(size)
        )
        calls = " ".join(
            f"V{n} v{n}; v{n}.v = 1; o[0] = pick(v{n}); o[1] = pick(v{n});"
            for n in range(size)
        )
        path.write_text(
            f'{FIELD}{functions}\nextern "C" __global__ void k(int* o) {{ {calls} }}',
            encoding="utf-8",
        )
        crosstl.translate(str(path), backend="cgl", format_output=False)
        counts.append(len(compared))
    assert counts == [20, 40]


# How ``a`` is declared, the overloads, and the one that ``pick(a)`` means by GCC and Clang.
DEDUCED = [
    ("volatile auto a = 1;", "long|const int&", 0),
    ("int seed = 1; volatile auto a = seed;", "long|const int&", 0),
    ("volatile int seed = 1; auto& a = seed;", "long|const int&", 0),
    (
        "const volatile int seed = 1; auto& a = seed;",
        "long|const int&|volatile int&",
        0,
    ),
    ("const auto a = 1;", "long|int&", 0),
    ("static const auto a = 1;", "long|int&", 0),
    ("constexpr auto a = 1;", "long|int&", 0),
    ("auto const a = 1;", "long|int&", 0),
    ("int seed = 1; const auto& a = seed;", "long|int&", 0),
    ("const int seed = 1; auto& a = seed;", "long|int&", 0),
    ("const int seed = 1; auto&& a = seed;", "long|int&", 0),
    ("const int seed = 1; decltype(auto) a = seed;", "long|int&", 0),
    ("volatile int seed = 1; decltype(auto) a = (seed);", "long|const int&", 0),
    (
        "bool c = o[0] > 0; int i = 1; const int j = 2; decltype(auto) a = c ? i : j;",
        "long|int&",
        0,
    ),
    (
        "bool c = o[0] > 0; int i = 1; const int j = 2; auto& a = c ? i : j;",
        "long|int&",
        0,
    ),
    ("V v; v.v = 1; volatile auto& a = v.v;", "long|const int&", 0),
    ("const V v = {1}; auto& a = v.v;", "long|int&", 0),
    ("const int seeds[2] = {1, 2}; auto& a = seeds[1];", "long|int&", 0),
    ("int i = 1; auto& a = same(i);", "long|int&", 0),
    ("int i = 1; auto& a = alike(i);", "long|int&", 0),
    ("Box b; b.v = 1; auto& a = b.get();", "long|int&", 0),
    ("int i = 1; const int* p = &i; auto& a = *p;", "long|int&", 0),
    ("int i = 1; const int* p = &i; auto a = p;", "bool|int*", 0),
    ("int i = 1; const auto* a = &i;", "bool|int*", 0),
    ("int i = 1; const auto* a = (int*)&i;", "bool|int*", 0),
    ("int i = 1; volatile auto* a = (int*)&i;", "bool|int*", 0),
    ("int i = 1; const auto a = &i;", "const void*|int*&", 0),
    ("int i = 1; const auto a = (int*)&i;", "const void*|int*&", 0),
    ("int i = 1; volatile auto a = (int*)&i;", "const void*|int* const&", 0),
    ("const int seeds[2] = {1, 2}; auto a = seeds;", "bool|int*", 0),
    ("const int seeds[2] = {1, 2}; auto& a = seeds;", "bool|int*", 0),
    # Copies have no qualifiers of what they copy.
    ("volatile int seed = 1; auto a = seed;", "long|const int&", 1),
    ("const int seed = 1; auto a = seed;", "long|int&", 1),
    ("const V v = {1}; auto a = v.v;", "long|int&", 1),
    ("int i = 1; auto a = same(i);", "long|int&", 1),
    ("int i = 1; int* const p = &i; auto a = p;", "const void*|int*&", 1),
    ("int seed = 1; auto& a = seed;", "long|int&", 1),
    ("int seed = 1; auto&& a = seed;", "long|int&", 1),
    ("volatile auto a = 1;", "long|const volatile int&", 1),
    ("volatile int seed = 1; auto& a = seed;", "long|volatile int&", 1),
    ("const auto a = 1;", "long|const int&", 1),
    ("int i = 1; const auto* a = &i;", "bool|const int*", 1),
]
# The same for other arguments, whose type may be known in part only.
PASSED = [
    ("const V v = {1};", "&v.v", "bool|int*", 0),
    ("V v; v.v = 1; const V* p = &v;", "&p->v", "bool|int*", 0),
    ("int i = 1;", "same(i)", "long|int&", 0),
    ("int i = 1;", "&same(i)", "bool|int*", 0),
    ("V v; v.v = 1;", "&v.v", "bool|int*", 1),
    ("int i = 1;", "same(i)", "long|const int&", 1),
    ("const V v = {1}; decltype(auto) b = (v.v);", "b", "long|int&", 0),
]


def deduced_program(declaration, argument, parameters, unknown):
    """Overloads of ``pick``, of which only number ``unknown`` has a type that cannot be told."""
    bodies = [f"{{ return {number}; }}" for number, _ in enumerate(parameters)]
    bodies[unknown] = UNKNOWN_BODY.replace("return x +", "return")
    functions = " ".join(
        f"constexpr int pick({given}) {body}" for given, body in zip(parameters, bodies)
    )
    return (
        "struct V { int v; }; struct Box { int v; __device__ const int& get() const { return v; } };\n"
        "__device__ const int& same(const int& x) { return x; } __device__ const auto& alike(int& x) { return x; }\n"
        f'{functions}\nextern "C" __global__ void k(int* o) {{ {declaration} o[0] = pick({argument}); }}'
    )


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize(
    "declaration, argument, parameters, taken",
    [(declaration, "a", *rest) for declaration, *rest in DEDUCED] + PASSED,
)
def test_deduced_variables_choose_overloads_with_their_qualifiers(
    tmp_path, declaration, argument, parameters, taken, suffix
):
    """The type that cannot be told is refused in the overload that the call means, and only there."""
    path = tmp_path / f"program{suffix}"
    parameters = parameters.split("|")
    for number, _ in enumerate(parameters):
        source = deduced_program(declaration, argument, parameters, number)
        path.write_text(source, encoding="utf-8")
        if number == taken:
            with pytest.raises(ImportRefused, match="cannot be told"):
                crosstl.translate(str(path), backend="cgl", format_output=False)
        elif (
            argument == "a"
        ):  # The overloads that other arguments do not surely rule out stay.
            crosstl.translate(str(path), backend="cgl", format_output=False)


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_a_deduced_result_that_cannot_be_told_gets_no_name(tmp_path, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(
        "__device__ const auto& read(int& x) { return missing(x); }\n"
        'extern "C" __global__ void k(int* o) { int i = 1; o[0] = read(i); }',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing"):
        crosstl.translate(str(path), backend="cuda", format_output=False)
