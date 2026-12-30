"""Enumerations declared in a function become module-scope enumerations, as local structures do."""

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.local_structs import (
    LocalStructUnsupportedError,
    hoist_local_structs,
)
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

TARGETS = ["glsl", "hlsl", "metal", "wgsl", "cuda", "hip", "slang", "rust"]
KERNELS = {
    "cu": "__global__ void k(int* o) { %s }",
    "hip": "__global__ void k(int* o) { %s }",
    "cl": "__kernel void k(__global int* o) { %s }",
}


def crossgl(body, before=""):
    return (
        f"{before}\nshader S {{ compute {{ void main("
        "@group(0) @binding(0) var<storage, read_write> o: array<i32>) "
        f"{{ {body} }} }} }}"
    )


def translate(tmp_path, source, target, extension="cgl"):
    path = tmp_path / f"program.{extension}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def test_the_enumeration_moves_to_the_program():
    program = Parser(
        Lexer(crossgl("enum E { A, B = 5 } E e = E::B; o[0] = int(e);")).tokens
    ).parse()
    assert hoist_local_structs(program, "metal") == 1
    assert [item.name for item in program.structs] == ["main_E"]
    declaration = next(iter(program.stages.values())).entry_point.body.statements[0]
    assert declaration.var_type.name == "main_E"
    assert declaration.initial_value.name == "main_E::B"


@pytest.mark.parametrize("target", TARGETS)
def test_a_local_enumeration_reads_as_one_of_the_program(tmp_path, target):
    uses = (
        "%s e = %s::B; if (o[1] > 0) { e = %s::C; } "
        "switch (e) { case %s::B: o[0] = 1; break; default: o[0] = int(%s::C); break; }"
    )
    members = "{ A, B = 5, C };"
    local = crossgl(f"enum E {members} " + uses.replace("%s", "E"))
    outside = crossgl(uses.replace("%s", "main_E"), f"enum main_E {members}")
    assert translate(tmp_path, local, target) == translate(tmp_path, outside, target)


def test_a_nested_block_hides_the_outer_enumeration(tmp_path):
    source = crossgl(
        "enum E { A = 1 }; { enum E { A = 2 }; o[0] = int(E::A); } o[1] = int(E::A);",
        "enum E { A = 3 };",
    )
    code = translate(tmp_path, source, "hlsl")
    assert "static const int main_E_A = 1;" in code
    assert "static const int main_E_1_A = 2;" in code
    assert "o[0] = int(main_E_1_A);" in code
    assert "o[1] = int(main_E_A);" in code


@pytest.mark.parametrize("target", ["metal", "hip"])
@pytest.mark.parametrize("extension", KERNELS)
def test_functions_may_declare_equal_names(tmp_path, extension, target):
    device = "" if extension == "cl" else "__device__ "
    functions = "".join(
        f"{device}int f{value}(int x) {{ enum E {{ A = {value} }}; return x + A; }}\n"
        for value in (3, 4)
    )
    code = translate(
        tmp_path,
        functions + KERNELS[extension] % "o[0] = f3(o[1]) + f4(o[2]);",
        target,
        extension,
    )
    assert "f3_E" in code and "f4_E" in code


@pytest.mark.parametrize("extension", KERNELS)
@pytest.mark.parametrize(
    "body",
    [
        "enum E { A, B = 5, C }; E e = B; o[0] = e + C;",
        "typedef enum { A, B = 5 } E; E e = B; o[0] = e;",
        "enum { A = 3, B }; o[0] = B;",
        "if (o[1]) { enum E { A = 2 }; o[0] = A; }",
        "for (int i = 0; i < 2; i++) { enum E { A = 2 }; o[i] = A; }",
        "enum { N = 4 }; int a[N]; a[0] = 1; o[0] = a[0] + N;",
    ],
)
def test_kernels_may_declare_enumerations(tmp_path, extension, body):
    code = translate(tmp_path, KERNELS[extension] % body, "metal", extension)
    assert "enum " not in code
    assert "o[" in code


def test_an_enumeration_that_reads_a_local_variable_is_refused(tmp_path):
    source = crossgl("const int n = 4; enum E { A = n }; o[0] = int(E::A);")
    with pytest.raises(
        LocalStructUnsupportedError, match="enumeration 'E' declared in 'main' uses 'n'"
    ):
        translate(tmp_path, source, "metal")


VALUES = {
    "local variable named like the output": (
        "",
        "enum E { A = 5 }; int k_E_A = 11; o[0] = k_E_A + A;",
        [16, 0],
    ),
    "local variable named like the enumeration": (
        "",
        "enum E { A = 5 }; { int E = 11; o[0] = E + (int)E::A; } o[1] = A;",
        [16, 5],
    ),
    "loop variable named like the enumeration": (
        "",
        "enum E { A = 5 }; for (int E = 0; E < 3; E++) { o[0] += E * (int)E::A; } o[1] = A;",
        [15, 5],
    ),
    "outer enumeration with other enumerators": (
        "enum E { A = 3 };",
        "enum E { B = 5 }; o[0] = A + B; o[1] = B;",
        [8, 5],
    ),
    "outer enumeration behind the block": (
        "enum E { A = 3 };",
        "{ enum E { B = 5 }; E e = B; o[0] = (int)e + A; } E e = A; o[1] = (int)e;",
        [8, 3],
    ),
    "three levels": (
        "enum E { A = 3 };",
        "enum E { B = 5 }; { enum E { C = 7 }; o[0] = A * 100 + B * 10 + C; } E e = E::B; o[1] = (int)e;",
        [357, 5],
    ),
    "own enumerators": (
        "",
        "enum E { A = 5, B = A + 2, C = A * B }; o[0] = C; o[1] = (int)E::B;",
        [35, 7],
    ),
    "outer enumerator in the initial value of one with its name": (
        "",
        "enum E { A = 3 }; { enum E { A = A + 2 }; o[0] = A; } o[1] = A;",
        [5, 3],
    ),
    "outer and own enumerator in initial values": (
        "enum E { A = 3 };",
        "enum E { A = A + 2, B = A + 1 }; o[0] = A; o[1] = B;",
        [5, 6],
    ),
    "outer enumerator before the own one": (
        "",
        "enum E { A = 3 }; { enum E { B = A + 2, A = 9 }; o[0] = A * 10 + B; } o[1] = A;",
        [95, 3],
    ),
    "initial values on three levels": (
        "enum E { A = 3 };",
        "enum E { A = A + 2, B = A + 1 }; { enum E { B = B * 2, A = A + B, C }; o[0] = B * 100 + C; } "
        "o[1] = A * 10 + B;",
        [1218, 56],
    ),
    "initial value that is only the name": (
        "",
        "enum E { A = 3 }; { enum F { A = A, B, C = A + B }; o[0] = A * 10 + C; } o[1] = A;",
        [37, 3],
    ),
}


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("before, body, expected", VALUES.values(), ids=list(VALUES))
def test_a_name_means_what_it_means_in_the_source(
    tmp_path, target, extension, before, body, expected
):
    source = f'{before}\nextern "C" __global__ void k(int* o) {{ {body} }}'
    code = translate(tmp_path, source, target, extension)
    caller = "float* o; void compute_main() { int v[2] = {}; k(v); o[0] = v[0]; o[1] = v[1]; }"
    assert run_on_host(tmp_path, f"{code}\n{caller}", {"o": [0, 0]})["o"] == expected


@pytest.mark.parametrize("extension", ["cu", "hip"])
@pytest.mark.parametrize("target", ["hlsl", "glsl"])
def test_constants_of_the_output_do_not_meet_other_names(tmp_path, target, extension):
    def body(name):
        before, text, _expected = VALUES[name]
        source = f"{before}\n{KERNELS[extension] % text}"
        return translate(tmp_path, source, target, extension)

    code = body("local variable named like the output")
    assert "const int k_E_1_A = 5;" in code
    assert "(k_E_A + k_E_1_A)" in code
    code = body("local variable named like the enumeration")
    assert "(E + int(k_E_A))" in code
    assert "o[1] = k_E_A;" in code.replace("int(k_E_A);", "k_E_A;")
    code = body("outer enumeration with other enumerators")
    assert "const int E_A = 3;" in code and "const int k_E_B = 5;" in code
    assert "(E_A + k_E_B)" in code


def test_an_initial_value_reads_the_enumerators_before_it(tmp_path):
    source = crossgl(
        "enum E { A = 3 }; { enum E { A = E::A + 2, B = E::A + 1 }; o[0] = int(E::B); } o[1] = int(E::A);"
    )
    code = translate(tmp_path, source, "hlsl")
    assert "static const int main_E_1_A = (main_E_A + 2);" in code
    assert "static const int main_E_1_B = (main_E_1_A + 1);" in code
    assert "o[0] = main_E_1_B;" in code.replace("int(main_E_1_B)", "main_E_1_B")
    assert "o[1] = main_E_A;" in code.replace("int(main_E_A)", "main_E_A")


def test_a_function_or_a_variable_may_have_the_name_of_an_output_constant(tmp_path):
    source = crossgl(
        "enum E { A = 5 }; o[0] = main_E_A() + int(E::A) + main_E_1_A;",
        "const int main_E_1_A = 2; fn main_E_A() -> i32 { return 1; }",
    )
    code = translate(tmp_path, source, "hlsl")
    assert "static const int main_E_2_A = 5;" in code


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_an_enumerator_that_a_scoped_enumeration_hides_is_refused(tmp_path, extension):
    outer = "enum Mode { Low = 1, High };\n"
    body = "enum class Mode { Low = 7 }; o[0] = (int)Mode::Low + %s;"
    with pytest.raises(Exception, match="'Low' is an enumerator") as refused:
        translate(
            tmp_path, outer + KERNELS[extension] % (body % "Low"), "hlsl", extension
        )
    assert getattr(refused.value, "code", None)
    code = translate(
        tmp_path, outer + KERNELS[extension] % (body % "High"), "hlsl", extension
    )
    assert "k_Mode_Low" in code and "Mode_High" in code


def test_an_enumeration_that_reads_a_variable_before_its_own_enumerator_is_refused(
    tmp_path,
):
    source = crossgl("const int B = 4; enum E { A = B, B = 1 }; o[0] = int(E::A);")
    with pytest.raises(LocalStructUnsupportedError, match="uses 'B'"):
        translate(tmp_path, source, "metal")
