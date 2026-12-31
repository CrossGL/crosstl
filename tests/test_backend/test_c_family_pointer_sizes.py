"""``sizeof`` and ``alignof`` of pointers, references and template parameters in CUDA and HIP programs."""

import pytest

import crosstl
from crosstl.backend.CUDA.CudaLexer import CudaLexer
from crosstl.backend.CUDA.pointer_sizes import pointer_size_tokens
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

SUFFIXES = [".cu", ".hip"]
# The operand of ``sizeof`` in a template with the parameter ``T``, and its size for ``T = short``.
OPERANDS = {
    "T": 2,
    "T*": 8,
    "T**": 8,
    "const T*": 8,
    "T const*": 8,
    "T* const": 8,
    "T* __restrict__": 8,
    "T&": 2,
    "const T&": 2,
    "const T": 2,
    "T const volatile": 2,
    "T*&": 8,
    "T*[4]": 32,
    "T*[2][3]": 48,
    "T(*)[4]": 8,
    "T(*)(T, int)": 8,
    "Pair<T>*": 8,
    "Pair<T*>": 16,
    "typename Kind::type": 1,
    "typename Kind::type*": 8,
    "decltype(a)*": 8,
    "local": 2,
    "*pointer": 2,
}
# What stands in front of a kernel, its statements, and what it stores in ``o[0]``.
PROGRAMS = {
    "alignof": ("", "o[0] = alignof(int*) * 10 + alignof(short);", 82),
    "a type of the program": ("struct S { int a; char b; }; typedef unsigned char u8; typedef int* ip;", "o[0] = sizeof(S*) + 10 * sizeof(S) + 100 * sizeof(u8*) + 1000 * sizeof(ip*);", 8888),
    "a product": ("", "int a = 3, b = 4; o[0] = sizeof(a * b) + 10 * sizeof(a) * b;", 164),
    "a bitwise and": ("", "long long a = 3; int b = 4; o[0] = sizeof(a & b);", 8),
    "an extent": ("", "int t[sizeof(int)]; t[3] = 5; o[0] = t[3] + sizeof(t);", 21),
    "an extent of a pointer": ("", "int t[sizeof(int*) * 2]; t[15] = 5; o[0] = t[15] + sizeof(t);", 69),
    "an extent of a variable": ("", "int x = 1; int t[sizeof(x)]; t[3] = 5; o[0] = t[3];", 5),
    "a table of the program": ("__device__ int t[sizeof(double) * 2];", "t[15] = 3; o[0] = t[15];", 3),
    "a constant": ("constexpr int N = sizeof(void*) * 3;", "int t[N]; t[23] = 1; o[0] = sizeof(t);", 96),
    "a template argument": ("template <int K> __device__ int f() { return K; }", "o[0] = f<sizeof(void*)>();", 8),
    "padding": ("struct S { int a; char rest[16 - sizeof(int)]; int b; };", "S s; s.b = 1; o[0] = s.b + sizeof(S);", 21),
    "padding for a parameter": ("template <typename T> struct S { T a; char rest[8 - sizeof(T)]; int b; };", "S<short> s; s.b = 3; o[0] = s.b + sizeof(S<short>);", 15),
    "an extent for a parameter": ("template <typename T> __device__ int f(T a) { char t[16 / sizeof(T)]; t[1] = 5; return t[1] + sizeof(t); }", "o[0] = f(1.0) + 100 * f(1);", 907),
}  # fmt: skip
# The declarations of names that stand for a type of 8 bytes in most programs.
ALIASES = {
    "an alias": "using int64_t = char;",
    "a typedef": "typedef int int64_t;",
    "a structure": "struct int64_t { char c; };",
    "a variable": "int int64_t = 3;",
}


def stored(tmp_path, source, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend="cuda", format_output=False)
    code += "\nfloat* o;\nvoid compute_main() { int v[1] = {0}; k(v); o[0] = v[0]; }\n"
    return run_on_host(tmp_path, code, {"o": [-1]})["o"]


def kernel(body):
    return f'\nextern "C" __global__ void k(int* o) {{ {body} }}\n'


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("operand, size", OPERANDS.items())
def test_sizes_in_a_template(tmp_path, operand, size, suffix):
    source = (
        "template <typename T> struct Pair { T a; T b; }; struct Byte { typedef char type; };\n"
        "template <typename T, typename Kind> __device__ int f(T a, Kind kind) {\n"
        f"  T local = a; T* pointer = &local; *pointer = 1; return sizeof({operand}); }}\n"
    )
    source += kernel("short s = 1; Byte b; o[0] = f(s, b);")
    assert stored(tmp_path, source, suffix) == [size]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("before, body, value", PROGRAMS.values(), ids=PROGRAMS)
def test_programs_with_sizes(tmp_path, before, body, value, suffix):
    assert stored(tmp_path, before + kernel(body), suffix) == [value]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("alias", ALIASES.values(), ids=ALIASES)
@pytest.mark.parametrize(
    "size, value",
    [
        ("sizeof(int*)", 8),
        ("sizeof(int*[3])", 24),
        ("sizeof(int*[2][3])", 48),
        ("sizeof(int (*)[3])", 8),
        ("alignof(int*)", 8),
    ],
)
def test_no_name_of_the_program_changes_the_size(tmp_path, size, value, alias, suffix):
    assert stored(tmp_path, kernel(f"{alias} o[0] = {size};"), suffix) == [value]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_an_alias_of_the_program_does_not_change_an_extent(tmp_path, suffix):
    source = (
        "typedef char int64_t;\ntemplate <int N> __device__ int f() { return N; }\n"
    )
    body = "int t[sizeof(int*)]; t[7] = 5; o[0] = t[7] + 10 * f<sizeof(int*[3])>();"
    assert stored(tmp_path, source + kernel(body), suffix) == [245]


@pytest.mark.parametrize("suffix", SUFFIXES)
def test_host_code_that_allocates_pointers_is_read(tmp_path, suffix):
    source = (
        "template <typename real> void rows(int n) {\n"
        "  real** list = (real**)malloc(n * sizeof(real*)); free(list); }\n"
    )
    assert stored(tmp_path, source + kernel("o[0] = 4;"), suffix) == [4]


@pytest.mark.parametrize("suffix", SUFFIXES)
@pytest.mark.parametrize("name", ["T", "real", "value_type"])
def test_a_cast_to_a_pointer_to_a_parameter(tmp_path, name, suffix):
    source = (
        f"template <typename {name}> __device__ {name} f(int a) "
        f"{{ {name} r = *({name}*)(&a); return r; }}\n"
    )
    assert stored(tmp_path, source + kernel("o[0] = f<int>(6);"), suffix) == [6]


@pytest.mark.parametrize(
    "source, expected",
    [
        ("sizeof(S<int*>)", None),
        ("sizeof(a * b)", None),
        ("sizeof *p", None),
        ("sizeof...(Ts)", None),
        ("sizeof(int[4])", None),
        ("sizeof(int (*[3])(int))", None),
        ("sizeof(A<int (*)(int)>)", None),
        ("sizeof(T*) + sizeof(U**)", "sizeof(double) + sizeof(double)"),
        ("n * sizeof(const S<int, 2> * const)", "n * sizeof(double)"),
        ("sizeof(T&&)", "sizeof(T)"),
        ("sizeof(const unsigned int &)", "sizeof(unsigned int)"),
    ],
)
def test_which_operands_are_rewritten(source, expected):
    def read(text):
        return CudaLexer(text).tokenize()[:-1]

    tokens = pointer_size_tokens(read(source), lambda token: token[1], read)
    assert tokens == read(expected or source)
