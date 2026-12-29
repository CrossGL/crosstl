"""Variables declared with their enumeration, and ``enum Mode`` as a type, in CUDA and HIP sources."""

import pytest

import crosstl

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
