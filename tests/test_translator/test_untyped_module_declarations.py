"""``let`` and ``var`` outside a function take their initializer's type (#3579), and its values where a target allows.

``let scale = 2.0;`` at stage scope reached the generators without a type: HLSL and GLSL output left the declaration
out and still read ``scale``.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator import ast as A
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser
from crosstl.translator.refusals import CrossGLSyntaxError
from crosstl.translator.semantics import UntypedDeclarationError, apply_rule_carrying

PROGRAM = """
shader P {
    struct S { float a; vec2 b; };
    S make(float q) { return S(q, vec2(q)); }
    float square(float x) { return x * x; }
    %s
    compute {
        buffer float data[];
        %s
        void main() { data[0] = %s; }
    }
}
"""


def _translate(tmp_path, backend, program="", stage="", use="1.0"):
    path = tmp_path / "probe.cgl"
    path.write_text(PROGRAM % (program, stage, use))
    return crosstl.translate(str(path), backend=backend, format_output=False)


def _typed(program="", stage="", target="metal"):
    source = PROGRAM % (program, stage, "1.0")
    shader = Parser(Lexer(source).tokens).parse()
    apply_rule_carrying(shader, "cgl", target)
    variables = list(shader.global_variables)
    for block in shader.stages.values():
        variables.extend(block.local_variables)
    return {v.name: v for v in variables if v.name != "data"}


@pytest.mark.parametrize("scope", ["program", "stage"])
@pytest.mark.parametrize(
    ("value", "spelling"),
    [
        ("2.0", "float"),
        ("-3", "int"),
        ("3u", "uint"),
        ("true", "bool"),
        ("1.0 < 2.0", "bool"),
        ("vec3(1.0) * 2.0", "vec3"),
        ("ivec2(1, 2).yx", "ivec2"),
        ("mat3(1.0)", "mat3"),
        ("mat3(1.0) * vec3(1.0)", "vec3"),
        ("S(1.0, vec2(2.0))", "S"),
        ("make(2.0)", "S"),
        ("square(2.0)", "float"),
    ],
)
def test_the_initializer_gives_the_type(scope, value, spelling):
    from crosstl.translator.semantics.array_values import type_from_spelling

    typed = _typed(**{scope: f"let x = {value};"})["x"].var_type
    assert repr(typed) == repr(
        A.NamedType("S") if spelling == "S" else type_from_spelling(spelling)
    )


def test_array_literals_and_earlier_declarations_give_the_type():
    typed = _typed("let a = [1.0, 2.0, 3.0];", "let b = a; let c = b[1]; var d = c;")
    for name in ("a", "b"):
        assert typed[name].var_type.element_type.name == "float"
        assert typed[name].var_type.size.value == 3
    assert typed["c"].var_type.name == typed["d"].var_type.name == "float"


def test_only_an_immutable_constant_becomes_a_constant():
    typed = _typed(
        "let a = 2; var b = 2; let mut c = 2;", "let d = a + 1; let e = data[1];"
    )
    assert typed["a"].qualifiers == ["constant"]
    assert typed["d"].qualifiers == ["const"]
    for name in ("b", "c", "e"):
        assert not {"const", "constant"} & set(typed[name].qualifiers)


@pytest.mark.parametrize(
    ("backend", "declaration"),
    [
        ("directx", r"static const float scale = 2\.0;"),
        ("opengl", r"const float scale = 2\.0;"),
        ("wgsl", r"const scale: f32 = 2\.0;"),
        ("metal", r"float scale = 2\.0;"),
        ("slang", r"static const float scale = 2\.0;"),
    ],
)
@pytest.mark.parametrize("scope", ["program", "stage"])
def test_a_let_is_declared_where_it_is_read(tmp_path, backend, declaration, scope):
    code = _translate(tmp_path, backend, use="scale", **{scope: "let scale = 2.0;"})
    assert re.search(declaration, code), code
    assert "uniform float scale" not in code


@pytest.mark.parametrize("backend", ["directx", "opengl", "wgsl", "vulkan", "metal"])
def test_a_let_sizes_an_array(tmp_path, backend):
    code = _translate(
        tmp_path,
        backend,
        program="let N = 4;",
        stage="shared float cells[N];",
        use="cells[1]",
    )
    assert code


@pytest.mark.parametrize("scope", ["program", "stage"])
@pytest.mark.parametrize("keyword", ["var", "let"])
def test_a_declaration_with_neither_type_nor_value_is_refused(tmp_path, scope, keyword):
    with pytest.raises(CrossGLSyntaxError, match=f"'{keyword} x;' has no type"):
        _translate(tmp_path, "metal", **{scope: f"{keyword} x;"})


def test_an_initializer_without_a_known_type_is_refused(tmp_path):
    with pytest.raises(UntypedDeclarationError, match="declaration of 'x'"):
        _translate(tmp_path, "metal", stage="let x = {};")


INITIALIZED = """
    float base = 2.0;
    float scaled = base * 3.0;
    const float squared = square(base);
    uint index = gl_GlobalInvocationID.x * 2u;
    const float folded = 4.0;
    float kept = folded * 2.0;
"""


@pytest.mark.parametrize(
    ("backend", "checker"),
    [("wgsl", ["naga", "{}"]), ("vulkan", ["spirv-as", "{}", "-o", "{}.spv"])],
)
def test_initializers_that_read_values_run_in_the_entry_point(
    tmp_path, backend, checker
):
    code = _translate(
        tmp_path,
        backend,
        stage=INITIALIZED,
        use="scaled + squared + float(index) + kept",
    )
    if backend == "wgsl":
        assert "var<private> scaled: f32;" in code
        entry = code[code.index("fn compute_main") :]
        assert (
            entry.index("scaled = (base * 3.0);")
            < entry.index("squared = square(")
            < entry.index("index = ")
            < entry.index("data[0]")
        )
        assert "kept = " not in entry
    else:
        module_scope = code.split(" = OpFunction ", 1)[0]
        assert not re.search(r"= Op(Load|FMul|FunctionCall) ", module_scope)
    if shutil.which(checker[0]) is None:
        pytest.skip(f"needs {checker[0]}")
    path = tmp_path / ("out.wgsl" if backend == "wgsl" else "out.spvasm")
    path.write_text(code)
    subprocess.run([part.format(path) for part in checker], check=True)
    if backend == "vulkan":
        subprocess.run(["spirv-val", f"{path}.spv"], check=True)
