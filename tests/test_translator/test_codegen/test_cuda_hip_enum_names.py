"""Enum constants of CUDA and HIP output share no name with the rest of the program."""

import re

import pytest

import crosstl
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


def test_a_constant_gives_way_to_a_declared_name(tmp_path):
    source = (
        "enum class E { A = 5 };\n" + KERNEL % "int E_A = n; o[0] = (int)E::A + E_A;"
    )
    code = translate(tmp_path, source, "cuda")
    assert "enum E { E_A_ = 5 };" in code
    assert "static_cast<int>(E_A_) + E_A" in code


def test_crossgl_may_name_a_constant_without_its_enum(tmp_path, target):
    source = (
        "enum E { A = 1, B = A | 4 }\nshader S { compute { void main("
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>) "
        "{ E e = B; o[0] = int(e) + int(A); } } }"
    )
    code = translate(tmp_path, source, target, "cgl")
    assert " e = E_B;" in code
    assert "o[0] = (int(e) + int(E_A));" in code
