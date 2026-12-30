"""Variables declared with their enumeration, and ``enum Mode`` as a type, in CUDA and HIP sources."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

ENUM = "enum E { A, B = 5 };\n"
KERNEL = "__global__ void k(int* o) { %s }"

# Each source next to the same program with the enumeration declared first and named without ``enum``.
SOURCES = {
    "variable": (ENUM + KERNEL % "enum E e = B; o[0] = e;", "E e = B; o[0] = e;"),
    "constant": (
        ENUM + KERNEL % "const enum E e = B; o[0] = e;",
        "const E e = B; o[0] = e;",
    ),
    "array": (
        ENUM + KERNEL % "enum E e[2] = {A, B}; o[0] = e[1];",
        "E e[2] = {A, B}; o[0] = e[1];",
    ),
    "pointer": (
        ENUM + KERNEL % "enum E e = B; enum E* p = &e; o[0] = *p;",
        "E e = B; E* p = &e; o[0] = *p;",
    ),
    "cast": (ENUM + KERNEL % "o[0] = (enum E)o[1] == B;", "o[0] = (E)o[1] == B;"),
    "loop": (
        ENUM + KERNEL % "for (enum E e = B; e != A; e = A) o[0] = e;",
        "for (E e = B; e != A; e = A) o[0] = e;",
    ),
    "function": (
        ENUM
        + "__device__ enum E f(enum E e) { return e; }\n"
        + KERNEL % "o[0] = f(B);",
        ENUM + "__device__ E f(E e) { return e; }\n" + KERNEL % "o[0] = f(B);",
    ),
    "member": (
        ENUM
        + "struct P { enum E e; int n; };\n"
        + KERNEL % "P p; p.e = B; o[0] = p.e;",
        ENUM + "struct P { E e; int n; };\n" + KERNEL % "P p; p.e = B; o[0] = p.e;",
    ),
    "with the enumeration": (
        "enum E { A, B = 5 } g = B, h = A;\n" + KERNEL % "o[0] = (int)g + (int)h;",
        ENUM + "E g = B, h = A;\n" + KERNEL % "o[0] = (int)g + (int)h;",
    ),
    "specifier before": (
        "static const enum E { A, B = 5 } g = B;\n" + KERNEL % "o[0] = (int)g;",
        ENUM + "static const E g = B;\n" + KERNEL % "o[0] = (int)g;",
    ),
    "specifier behind": (
        "enum E { A, B = 5 } const g = B;\n" + KERNEL % "o[0] = (int)g;",
        ENUM + "const E g = B;\n" + KERNEL % "o[0] = (int)g;",
    ),
    "enumeration without a name": (
        "enum { A, B = 5 } g = B;\n" + KERNEL % "o[0] = (int)g;",
        "enum g_type { A, B = 5 };\ng_type g = B;\n" + KERNEL % "o[0] = (int)g;",
    ),
    "typedef with a name": (
        "typedef enum E { A, B = 5 } F;\n"
        + KERNEL % "enum E e = B; F f = A; o[0] = e + f;",
        ENUM + "typedef E F;\n" + KERNEL % "E e = B; F f = A; o[0] = e + f;",
    ),
    "typedef with the same name": (
        "typedef enum E { A, B = 5 } E;\n"
        + KERNEL % "enum E e = B; E f = A; o[0] = e + f;",
        ENUM + KERNEL % "E e = B; E f = A; o[0] = e + f;",
    ),
    "opaque declaration": (
        "enum E : int;\nenum E : int { A, B = 5 };\n" + KERNEL % "o[0] = B;",
        "enum E : int { A, B = 5 };\n" + KERNEL % "o[0] = B;",
    ),
}


@pytest.fixture(params=["cu", "hip"])
def translate(request, tmp_path):
    def run(source, target="cgl"):
        path = tmp_path / f"program.{request.param}"
        path.write_text(source, encoding="utf-8")
        return crosstl.translate(str(path), backend=target, format_output=False)

    return run


@pytest.mark.parametrize("target", ["cgl", "metal"])
@pytest.mark.parametrize("source, plain", SOURCES.values(), ids=list(SOURCES))
def test_an_enumeration_reads_as_one_declared_on_its_own(
    translate, target, source, plain
):
    if "__global__" not in plain:
        plain = ENUM + KERNEL % plain
    code = translate(source, target)
    assert code == translate(plain, target)
    assert "o[0]" in code


def test_a_variable_may_have_the_name_of_its_enumeration(translate):
    code = translate(
        "enum mode { A, B = 5 };\n"
        "__device__ int f(int mode) { return mode; }\n" + KERNEL % "o[0] = f(B);",
        "metal",
    )
    assert "int f(int mode)" in code
    assert "f(mode_B)" in code


def test_other_declarations_are_left_alone(translate):
    source = "typedef enum { A, B = 5 } E;\n" + KERNEL % "E e = B; o[0] = e;"
    assert translate(source) == translate(ENUM + KERNEL % "E e = B; o[0] = e;")


@pytest.mark.parametrize(
    "declared, plain",
    [
        ("__constant enum E { A, B = 5 } g = B;\n", ENUM + "__constant E g = B;\n"),
        ("typedef enum E { A, B = 5 } E;\n", ENUM),
        ("typedef enum E { A, B = 5 } F;\n", ENUM + "typedef E F;\n"),
    ],
)
def test_opencl_c_reads_the_same_declarations(tmp_path, declared, plain):
    kernel = "__kernel void k(__global int* o) { enum E e = A; o[0] = e + B; }"
    path = tmp_path / "program.cl"
    codes = []
    for source in (declared + kernel, plain + kernel):
        path.write_text(source, encoding="utf-8")
        codes.append(crosstl.translate(str(path), backend="metal", format_output=False))
    assert codes[0] == codes[1]


MODE = "enum Mode { Off, On = 5 };\n"
# A variable, a parameter, a member or an enumerator called like the enumeration, and the value of ``o[0]``.
HIDDEN = {
    "field": (
        MODE + "struct Data { int Mode; };\n" + KERNEL % "enum Mode m = On; o[0] = m;",
        5,
    ),
    "parameter of another function": (
        MODE
        + "__device__ int f(int Mode) { return Mode + 1; }\n"
        + KERNEL % "enum Mode m = On; o[0] = m + f(2);",
        8,
    ),
    "local": (
        MODE + KERNEL % "int Mode = 11; enum Mode m = On; o[0] = (int)m + Mode;",
        16,
    ),
    "after a comparison": (
        MODE
        + KERNEL % "int a = 1 < 3, Mode = 11; enum Mode m = On; o[0] = a + m + Mode;",
        17,
    ),
    "after a conditional": (
        MODE
        + KERNEL
        % "int n = 4; int a = n ? 2 : 3, Mode = 11; enum Mode m = On; o[0] = a + m + Mode;",
        18,
    ),
    "after nested conditionals": (
        MODE
        + KERNEL
        % "int n = 4; int a = n < 9 ? n > 5 ? 1 : 2 : 3, Mode(n > 3), b = n > 2; enum Mode m = On; o[0] = a + b + m + Mode;",
        9,
    ),
    "between comparisons": (
        MODE
        + KERNEL
        % "int n = 4; int a = n < 3, Mode = n > 2; enum Mode m = On; o[0] = a + m + Mode;",
        6,
    ),
    "after a conditional label": (
        MODE
        + KERNEL
        % "int n = 1; switch (n) { case 1 ? 1 : 2: int a, Mode; a = 1; Mode = 11; enum Mode m = On; o[0] = a + m + Mode; }",
        17,
    ),
    "second local": (
        MODE + KERNEL % "int a = 1, Mode = 2; enum Mode m = On; o[0] = a + Mode + m;",
        8,
    ),
    "parameter": (
        MODE
        + "__device__ int f(int Mode, enum Mode m) { enum Mode n = m; return n + Mode; }\n"
        + KERNEL % "Mode q = On; o[0] = f(2, On) + q;",
        12,
    ),
    "local of a block": (
        MODE + KERNEL % "{ int Mode = 3; o[0] = Mode; } enum Mode m = On; o[0] += m;",
        8,
    ),
    "loop variable": (
        MODE
        + KERNEL
        % "for (int Mode = 1; Mode < 3; Mode++) o[0] += Mode; enum Mode m = On; o[0] += m;",
        8,
    ),
    "the variable itself": (
        MODE + KERNEL % "enum Mode Mode = On; enum Mode n = Mode; o[0] = Mode + n;",
        10,
    ),
    "member": (
        MODE
        + "struct D { int Mode; enum Mode e; __device__ int s() { enum Mode q = e; return Mode + q; } };\n"
        + KERNEL % "D d; d.Mode = 2; d.e = On; o[0] = d.s() + d.Mode;",
        9,
    ),
    "enumerator": (
        "enum Q { Q = 3, R };\n" + KERNEL % "enum Q q = R; o[0] = q + Q;",
        7,
    ),
    "opaque declaration after a directive": (
        "#include <hip/hip_runtime.h>\nenum Mode : int;\nenum Mode : int { Off, On = 5 };\n"
        + KERNEL % "o[0] = On;",
        5,
    ),
}
HIDDEN.update(
    {
        "enumerator of another enumeration": (
            MODE
            + "enum class Other { Mode = 3 };\n"
            + "__device__ int f(int Mode) { enum Mode m = On; return (int)m + Mode; }\n"
            + KERNEL % "o[0] = (int)Other::Mode + f(2);",
            10,
        ),
        "static member": (
            MODE
            + "struct S { static constexpr int Mode = 4; };\n"
            + KERNEL
            % "int Mode = 2; enum Mode m = On; o[0] = S::Mode * 10 + Mode + m;",
            47,
        ),
        "direct initialization": (
            MODE + KERNEL % "int Mode(11); enum Mode m = On; o[0] = (int)m + Mode;",
            16,
        ),
        "second direct initialization": (
            MODE
            + KERNEL
            % "int a(1), Mode(11); enum Mode m = On; o[0] = (int)m + Mode + a;",
            17,
        ),
        "braces": (
            MODE + KERNEL % "int Mode{11}; enum Mode m = On; o[0] = (int)m + Mode;",
            16,
        ),
        "pointer": (
            MODE
            + KERNEL
            % "int a = 3; int* Mode = &a; enum Mode m = On; o[0] = (int)m + *Mode;",
            8,
        ),
        "function": (
            MODE
            + "__device__ int Mode(int x) { return x + 1; }\n"
            + KERNEL % "enum Mode m = On; o[0] = m + Mode(2);",
            8,
        ),
        "conversions": (
            MODE + KERNEL % "int a = 2; enum Mode m = On; o[0] = a * Mode(5) + m;",
            15,
        ),
        "conversions in a list": (
            MODE
            + KERNEL
            % "int m[2] = {Mode(1), Mode(5)}; { int Mode = 1; enum Mode q = On; o[0] = q + Mode + m[1]; }",
            11,
        ),
        "member declared last": (
            MODE
            + "struct D { __device__ int s() { enum Mode q = On; return Mode + q; } int Mode; };\n"
            + KERNEL % "D d; d.Mode = 2; o[0] = d.s();",
            7,
        ),
        "member function outside its structure": (
            MODE
            + "struct D { int Mode; __device__ int s(); };\n"
            + "__device__ int D::s() { enum Mode q = On; return Mode + q; }\n"
            + KERNEL % "D d; d.Mode = 2; Mode m = On; o[0] = d.s() * 10 + m;",
            75,
        ),
        "member of a base": (
            MODE
            + "struct B { int Mode; };\n"
            + "struct D : B { __device__ int s() { enum Mode q = On; return Mode + q; } };\n"
            + KERNEL % "D d; d.Mode = 2; o[0] = d.s();",
            7,
        ),
        "template parameter": (
            MODE
            + "template <int Mode> __device__ int f() { enum Mode m = On; return m + Mode; }\n"
            + KERNEL % "Mode m = On; o[0] = f<3>() * 10 + m;",
            85,
        ),
        "loop over both branches": (
            MODE
            + KERNEL
            % "for (int Mode = 1; Mode < 3; Mode++) if (Mode == 1) { o[0] = Mode; } else { enum Mode m = On; o[0] += m + Mode; } Mode n = On; o[0] += n;",
            13,
        ),
        "enumeration in a namespace": (
            "namespace n { enum Mode { Off, On = 5 }; }\n"
            + KERNEL % "int Mode = 2; enum n::Mode m = n::On; o[0] = m + Mode;",
            7,
        ),
        "enumeration in a structure": (
            "struct S { enum Mode { Off, On = 5 }; };\n"
            + KERNEL % "int Mode = 2; S::Mode q = S::On; o[0] = q + Mode;",
            7,
        ),
    }
)
# The enumeration has its name back behind each of these.
HIDDEN.update(
    {
        "loop over branches without braces": (
            MODE
            + KERNEL
            % "for (int Mode = 2; Mode < 3; ++Mode) if (Mode == 1) o[0] = Mode; else { enum Mode m = On; o[0] = m + Mode; } Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
        "loops in loops": (
            MODE
            + KERNEL
            % "for (int Mode = 2; Mode < 3; ++Mode) for (int i = 0; i < 2; i++) if (i) o[0] += Mode; else if (Mode == 1) o[0] = 0; else { enum Mode m = On; o[0] = m + Mode; } Mode n = On; o[0] = o[0] * 10 + n;",
            95,
        ),
        "loop with a do loop": (
            MODE
            + KERNEL
            % "for (int Mode = 2; Mode < 3; ++Mode) do { enum Mode m = On; o[0] = m + Mode; } while (o[0] < 1); Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
        "pointer after a variable": (
            MODE
            + KERNEL
            % "{ int a = 2, *Mode = &a; enum Mode m = On; o[0] = (int)m + *Mode; } Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
        "variables after a block": (
            MODE
            + KERNEL
            % "{ if (o[0] > 9) { o[0] = 1; } int a = 1, Mode = a + 1; enum Mode m = On; o[0] = m + Mode; } Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
        "variables of a loop": (
            MODE
            + KERNEL
            % "for (int i = 0, Mode = 2; i < 1; i++) { enum Mode m = On; o[0] = m + Mode; } Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
        "array and reference": (
            MODE
            + KERNEL
            % "{ int a[2] = {1, 2}, Mode[2] = {3, 4}; int& b = a[1]; enum Mode m = On; o[0] = m + Mode[1] - b; } Mode n = On; o[0] = o[0] * 10 + n;",
            75,
        ),
    }
)
CALLER = "\nfloat* o; void compute_main() { int v[1] = {0}; k(v); o[0] = v[0]; }\n"


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("source, expected", HIDDEN.values(), ids=list(HIDDEN))
def test_a_name_that_a_variable_has_too(tmp_path, translate, target, source, expected):
    code = translate(source, target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0]})["o"] == [expected]


# The size of the enumeration, that of the variable that hides it, and the variable. Metal output has no ``sizeof``
# of an enumeration.
SIZES = {
    "decltype": (
        MODE
        + KERNEL
        % "short s = 3; decltype(s) Mode = 7; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "decltype with qualifiers": (
        MODE
        + KERNEL
        % "short s = 3; static const decltype(s) Mode = 7; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "decltype before const": (
        MODE
        + KERNEL
        % "short s = 3; decltype(s) const Mode{7}; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "later variable of a decltype": (
        MODE
        + KERNEL
        % "short s = 3; decltype(s) a = 1, Mode = 7; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "reference to a decltype": (
        MODE
        + KERNEL
        % "short s = 7; decltype(s)& Mode = s; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "decltype in a loop": (
        MODE
        + KERNEL
        % "short s = 3; o[0] = 0; for (decltype(s) Mode = 6; Mode < 8; Mode++) { o[0] += sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode; }",
        853,
    ),
    "typeof": (
        MODE
        + KERNEL
        % "short s = 3; __typeof__(s) Mode = 7; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
    "attribute before a list": (
        MODE
        + KERNEL
        % "alignas(8) short a = 1, Mode = 7; o[0] = sizeof(enum Mode) * 100 + sizeof(Mode) * 10 + Mode;",
        427,
    ),
}


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("source, expected", SIZES.values(), ids=list(SIZES))
def test_the_type_and_the_variable_have_their_own_size(
    tmp_path, translate, target, source, expected
):
    code = translate(source, target) + CALLER
    assert run_on_host(tmp_path, code, {"o": [0]})["o"] == [expected]


@pytest.mark.parametrize("source, expected", HIDDEN.values(), ids=list(HIDDEN))
def test_metal_reads_the_enumeration_too(translate, source, expected):
    code = translate(source, "metal")
    # An enumeration of a structure is read as its value.
    assert re.search(r"(_(On|R)|int q) = \d;", code)


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_name_in_brackets_hides_the_enumeration(tmp_path, target):
    # HIP's parser reads this declaration as a cast.
    body = (
        "{ int a = 2; int (*Mode) = &a; enum Mode m = On; o[0] = m + *Mode; } "
        "Mode n = On; o[0] = o[0] * 10 + n;"
    )
    path = tmp_path / "program.cu"
    path.write_text(MODE + KERNEL % body, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    assert run_on_host(tmp_path, code + CALLER, {"o": [0]})["o"] == [75]
