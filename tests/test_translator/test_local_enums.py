"""Enumerations declared in a function become module-scope enumerations, as local structures do."""

import pytest

import crosstl
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.semantics.local_structs import (
    LocalStructUnsupportedError,
    hoist_local_structs,
)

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
