"""Enum constants of CUDA and HIP output share no name with the rest of the program."""

import re

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host
from tools.coverage import validators

KERNEL = "__global__ void k(int* o, int n) { %s }"


@pytest.fixture(params=["cuda", "hip"])
def target(request):
    return request.param


def translate(tmp_path, source, target, extension="cu"):
    path = tmp_path / f"program.{extension}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    if validators.available(target):
        verdict = validators.validate(target, code, "compute")
        assert verdict.accepted, verdict.log
    return " ".join(code.split())


@pytest.mark.parametrize(
    "members, body, expected",
    [
        ("x = 5", "int x = o[1]; o[0] = (int)E::x + x;", "(static_cast<int>(E_x) + x)"),
        ("n = 5", "o[0] = (int)E::n + n;", "(static_cast<int>(E_n) + n)"),
        ("k = 5", "o[0] = (int)E::k;", "static_cast<int>(E_k)"),
        (
            "min = 5",
            "o[0] = (int)E::min + min(n, 3);",
            "(static_cast<int>(E_min) + min(n, 3))",
        ),
    ],
    ids=["local", "parameter", "function", "built-in"],
)
def test_a_constant_is_not_read_as_another_name(
    tmp_path, target, members, body, expected
):
    source = f"enum class E {{ {members} }};\n" + KERNEL % body
    assert f"o[0] = {expected};" in translate(tmp_path, source, target)


def test_two_enums_may_have_equal_constants(tmp_path, target):
    source = (
        "enum class E { A = 1, B };\nenum class F { A = 3, B = A + 4 };\n"
        + KERNEL % "o[0] = (int)E::B * 10 + (int)F::B;"
    )
    code = translate(tmp_path, source, target)
    assert "static_cast<int>(E_B) * 10" in code
    assert "+ static_cast<int>(F_B)" in code
    unscoped = re.findall(r"enum \w+ \{([^}]*)\}", code)
    names = [name for body in unscoped for name in re.findall(r"[A-Za-z_]\w*", body)]
    assert len(names) == len(set(names))


def test_crossgl_may_name_a_constant_without_its_enum(tmp_path, target):
    source = (
        "enum E { A = 1, B = A | 4 }\nshader S { compute { void main("
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>) "
        "{ E e = B; o[0] = int(e) + int(A); } } }"
    )
    code = translate(tmp_path, source, target, "cgl")
    assert " e = E_B;" in code
    assert "o[0] = (int(e) + int(E_A));" in code


# Declarations, helper functions and a body that starts with ``o[1] == 11``, and the value it leaves in ``o[0]``.
SCOPES = {
    "parameter of another function": (
        "enum E { A = 5 }",
        "int other(int A) { return A + 2; }",
        "o[0] = int(A) + other(o[1]);",
        18,
    ),
    "local of another block": (
        "enum E { A = 5 }",
        "",
        "{ int A = 9; o[1] = A; } o[0] = int(A) + o[1];",
        14,
    ),
    "local after the use": (
        "enum E { A = 5 }",
        "",
        "int x = int(A); int A = 9; o[0] = x * 10 + A;",
        59,
    ),
    "loop variable": (
        "enum E { A = 5 }",
        "",
        "int s = 0; for (int A = 0; A < 3; A++) { s += A; } o[0] = s * 10 + int(A);",
        35,
    ),
    "local in scope": (
        "enum E { A = 5 }",
        "",
        "int A = 9; if (o[1] > 0) { o[0] = A + int(E::A); }",
        14,
    ),
    "constant of a value": (
        "enum E { A = 5, B = A + 1 }\nenum F { A = 7, C = A + 1 }",
        "",
        "o[0] = int(B) * 10 + int(C);",
        68,
    ),
    "C++ name is a local": (
        "enum E { A = 5 }",
        "",
        "int E_A = o[1]; o[0] = int(A) + E_A;",
        16,
    ),
    "C++ name is a function": (
        "enum E { A = 5 }",
        "int E_A(int x) { return x * 2; }",
        "o[0] = int(E::A) + E_A(o[1]);",
        27,
    ),
    "C++ name is another constant": (
        "enum E { A_B = 5 }\nenum E_A { B = 7 }",
        "",
        "o[0] = int(E::A_B) * 10 + int(E_A::B);",
        57,
    ),
    "C++ name after the first is taken": (
        "enum E { A = 5, A_ = 6 }",
        "",
        "int E_A = o[1]; o[0] = int(E::A) * 100 + int(E::A_) * 10 + E_A;",
        571,
    ),
}


@pytest.mark.parametrize(
    "enums, functions, body, expected", SCOPES.values(), ids=list(SCOPES)
)
def test_each_use_reads_its_own_constant(
    tmp_path, target, enums, functions, body, expected
):
    path = tmp_path / "program.cgl"
    path.write_text(
        f"{enums}\nshader S {{ {functions} compute {{ void main("
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>) "
        f"{{ {body} }} }} }}",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    kernel = re.search(r"__global__ void (\w+)\(", code).group(1)
    code = code.replace(f"{kernel}(", "kernel_(")
    caller = (
        "float* o; void compute_main() { int v[2] = {0, 11}; kernel_(v); o[0] = v[0]; }"
    )
    assert run_on_host(tmp_path, f"{code}\n{caller}", {"o": [0]})["o"] == [expected]


@pytest.mark.parametrize(
    "fields, body, expected",
    [
        (
            "int A; int A_;",
            "Pair E; E.A = n; E.A_ = 13; int E_A = 2; o[0] = E.A + E_A;",
            13,
        ),
        ("int A;", "Pair E; E.A = n; int E_A = 2; o[0] = E.A + E_A;", 13),
        (
            "int A;",
            "int E_A = 2; { Pair E; E.A = n; E_A += E.A; } o[0] = E_A + (int)E::A;",
            18,
        ),
        ("int A;", "Pair E[2]; E[1].A = n; int E_A = 2; o[0] = E[1].A + E_A;", 13),
    ],
    ids=["colliding field", "no such field", "end of the scope", "array"],
)
@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_a_field_is_no_constant(tmp_path, target, extension, fields, body, expected):
    path = tmp_path / f"program.{extension}"
    path.write_text(
        f"enum class E {{ A = 5 }};\nstruct Pair {{ {fields} }};\n"
        f'extern "C" __global__ void k(int* o, int n) {{ {body} }}',
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend=target, format_output=False)
    caller = "float* o; void compute_main() { int v[1]; k(v, 11); o[0] = v[0]; }"
    assert run_on_host(tmp_path, f"{code}\n{caller}", {"o": [0]})["o"] == [expected]
