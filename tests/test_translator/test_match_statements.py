"""``match`` values inside expressions on every target, and every ``match`` in WGSL and OpenCL C output."""

import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.semantics.match_statements import MatchLoweringError
from tests.test_translator.test_slang_value_resizes import run_compute, run_tool
from tools.coverage import execution, validators

LANGUAGES = {
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
    "opengl": "glsl",
    "directx": "hlsl",
}

# ``k`` runs over 0 to 5; each body sets ``s``.
CASES = {
    "return": ("s = float(sign_of(k - 2));", [-1, -1, 0, 1, 1, 1]),
    "declaration": (
        "float x = match k { 0 => 1.5, 1 | 2 => 2.5, _ => 3.5 }; s = x;",
        [1.5, 2.5, 2.5, 3.5, 3.5, 3.5],
    ),
    "assignment": ("s = match k { 0 => 1.0, _ => 2.0 };", [1, 2, 2, 2, 2, 2]),
    "compound assignment": (
        "s = 1.0; s += match k { 0 => 1.0, _ => 2.0 };",
        [2, 3, 3, 3, 3, 3],
    ),
    "operand": (
        "s = 10.0 * (match k { 3 => { float q = 2.0; q * 2.0 } _ => 1.0 }) + float(k);",
        [10, 11, 12, 43, 14, 15],
    ),
    "two values": (
        "s = (match k { 0 => 1.0, _ => 2.0 }) * (match k { 1 => 3.0, _ => 5.0 });",
        [5, 6, 10, 10, 10, 10],
    ),
    "if condition": (
        "if (k == 1) { s = 9.0; } else if ((match k { 0 => 1, _ => 2 }) > 1) { s = 4.0; } else { s = 5.0; }",
        [5, 9, 4, 4, 4, 4],
    ),
    "loop condition": (
        "int n = k; while ((match n { 0 => 0, 3 => 0, _ => 1 }) > 0) { n--; if (n == 1) { continue; } s += 1.0; }",
        [0, 1, 1, 0, 1, 2],
    ),
    "for condition": (
        "for (int i = 0; i < (match k { 0 => 1, 1 => 4, _ => 2 }); i++) { s += 1.0; }",
        [1, 4, 2, 2, 2, 2],
    ),
    "guards": (
        "match k { n if n > 3 => { s = float(n * 2); } 2 => { s = 7.0; } n if n % 2 == 1 => { s = 8.0; } "
        "_ => { s = 9.0; } }",
        [9, 8, 7, 8, 8, 10],
    ),
    "guards that call functions": (
        "int m = k; match m { n if is_even(n) => { s = float(n) + 1.0; } _ if bumps(m) => { s = float(m) + 0.25; } "
        "1 => { s = 5.0; } _ => { s = 7.0; } }",
        [1, 5, 3, 4.25, 5, 6.25],
    ),
    "a name for a computed value": (
        "match k + 1 { 1 => { s = 0.5; } n => { s = float(n); } }",
        [0.5, 2, 3, 4, 5, 6],
    ),
    "a binding named like the value": (
        "match k { 0 => { s = 1.0; } k => { s = float(k) + 0.5; } }",
        [1, 1.5, 2.5, 3.5, 4.5, 5.5],
    ),
    "no arm": ("match k { 1 => { s = 1.0; } 4 => { s = 2.0; } }", [0, 1, 0, 0, 2, 0]),
    "structure": (
        "P p; p.x = k; p.y = 2.5; match p { P { x: 1, y } => { s = y; } P { x, .. } if x > 3 => { s = float(x); } "
        "_ => { s = 3.0; } }",
        [3, 2.5, 3, 3, 4, 5],
    ),
    "boolean": (
        "bool b = k > 2; s = match b { true => 1.0, false => 2.0 };",
        [2, 2, 2, 1, 1, 1],
    ),
    "break of the loop around it": (
        "for (int i = 0; i < 6; i++) { match i { 3 => { break; } _ => { s += float(k); } } }",
        [0, 3, 6, 9, 12, 15],
    ),
    "nested": (
        "s = match k { 0 => 1.0, _ => match k { 1 => 2.0, _ => 3.0 } };",
        [1, 2, 3, 3, 3, 3],
    ),
}


HELPERS = """int sign_of(int v) { return match v { 0 => 0, n if n > 0 => 1, _ => -1 }; }
    bool is_even(int v) { return v % 2 == 0; }
    bool bumps(inout int v) { v += 1; return v > 3; }"""


def _source(body):
    return f"""shader Matches {{
    struct P {{ int x; float y; }}
    {HELPERS}
    compute {{
        layout(local_size_x = 6) in;
        RWStructuredBuffer<float> o @binding(0);
        void main() {{
            int k = int(gl_GlobalInvocationID.x);
            float s = 0.0;
            {body}
            o[k] = s;
        }}
    }}
}}"""


def _translate(tmp_path, source, backend):
    path = tmp_path / "matches.cgl"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", LANGUAGES)
@pytest.mark.parametrize("case", CASES)
def test_values_on_vulkan(tmp_path, case, backend):
    body, expected = CASES[case]
    code = _translate(tmp_path, _source(body), backend)
    language = LANGUAGES[backend]
    if not (validators.available(language) and validators.command("spirv-as")):
        pytest.skip(f"no {language} compiler is installed")
    assembly = execution.as_spirv(language, code)
    assert assembly, code
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(assembly, encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    (results,) = run_compute(tmp_path, binary, [("f", [0.0] * 6)])
    assert results == expected


@pytest.mark.parametrize("backend", ("cuda", "hip"))
@pytest.mark.parametrize("case", CASES)
def test_values_in_host_cpp(tmp_path, case, backend):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler is installed")
    body, expected = CASES[case]
    source = f"""shader Matches {{
    struct P {{ int x; float y; }}
    {HELPERS}
    float probe(int k) {{ float s = 0.0; {body} return s; }}
    compute {{
        layout(local_size_x = 1) in;
        RWStructuredBuffer<float> o @binding(0);
        void main() {{ o[0] = probe(1); }}
    }}
}}"""
    code = _translate(tmp_path, source, backend)
    code = code[: code.index("__global__")].replace('extern "C"', "")
    lines = [line for line in code.splitlines() if not line.startswith("#")]
    program = tmp_path / "probe.cpp"
    program.write_text(
        "#include <cstdio>\n#define __device__\n#define __constant__\n"
        + "\n".join(lines)
        + '\nint main() { for (int k = 0; k < 6; k++) std::printf("%g ", probe(k)); }\n',
        encoding="utf-8",
    )
    binary = str(tmp_path / "probe")
    run_tool([compiler, "-std=c++17", "-w", str(program), "-o", binary])
    ran = subprocess.run([binary], capture_output=True, text=True, check=True)
    assert [float(value) for value in ran.stdout.split()] == expected


@pytest.mark.parametrize("backend", ("metal", "opencl", "mojo", "rust"))
@pytest.mark.parametrize("case", sorted(set(CASES) - {"structure"}))
def test_other_targets_write_no_node(tmp_path, case, backend):
    source = _source(CASES[case][0])
    if backend == "opencl":
        # OpenCL C output refuses a helper structure and function of this kind for reasons of its own.
        source = source.replace("struct P { int x; float y; }", "")
    code = _translate(tmp_path, source, backend)
    assert "MatchNode" not in code
    assert "None" not in code.replace("-> None", "")


@pytest.mark.parametrize("backend", ("wgsl", "vulkan", "opengl", "directx"))
def test_enumerators(tmp_path, backend):
    code = _translate(
        tmp_path,
        """shader Enums {
    enum Mode { Add, Scale, Skip }
    compute {
        layout(local_size_x = 1) in;
        RWStructuredBuffer<float> o @binding(0);
        void main() {
            Mode m = Mode::Scale;
            float x = match m { Mode::Add => 1.0, Mode::Scale => 2.0, Mode::Skip => 3.0 };
            o[0] = x;
        }
    }
}""",
        backend,
    )
    if not (
        validators.available(LANGUAGES[backend]) and validators.command("spirv-as")
    ):
        pytest.skip("no compiler is installed")
    text, binary = tmp_path / "out.spvasm", tmp_path / "out.spv"
    text.write_text(execution.as_spirv(LANGUAGES[backend], code), encoding="utf-8")
    run_tool(["spirv-as", "--target-env", "spv1.3", str(text), "-o", str(binary)])
    assert run_compute(tmp_path, binary, [("f", [0.0])]) == [[2.0]]


@pytest.mark.parametrize(
    "body, reason",
    [
        ("bool b = k > 1 && (match k { 0 => true, _ => false });", "not always"),
        ("s = k > 1 ? (match k { 0 => 1.0, _ => 2.0 }) : 0.0;", "branch of"),
        ("int n = k++ + (match k { 0 => 1, _ => 2 });", "order of evaluation"),
        ("do { k++; } while ((match k { 9 => 0, _ => 1 }) > 0);", "do-while"),
        ("match k { n if bumps(n) => { s = 1.0; } _ => { s = 2.0; } }", "a guard that"),
    ],
)
@pytest.mark.parametrize("backend", ("metal", "directx", "wgsl", "cuda"))
def test_matches_that_would_run_at_another_time_are_refused(
    tmp_path, backend, body, reason
):
    with pytest.raises(MatchLoweringError, match=reason) as refusal:
        _translate(tmp_path, _source(body), backend)
    assert refusal.value.code == f"project.translate.{backend}-match-unsupported"


def test_wgsl_refuses_a_value_without_an_arm_for_every_case(tmp_path):
    with pytest.raises(MatchLoweringError, match="an arm for every value"):
        _translate(tmp_path, _source("s = match k { 0 => 1.0, 1 => 2.0 };"), "wgsl")


@pytest.mark.parametrize("backend", ("wgsl", "opencl"))
def test_an_enumeration_with_data_is_refused_by_its_own_reason(tmp_path, backend):
    source = _source(
        "Shape q = Shape::Circle(2.0); s = match q { Shape::Circle(r) => r, Shape::Square(w) => w * w };"
    ).replace(
        "struct P { int x; float y; }", "enum Shape { Circle(float), Square(float) }"
    )
    with pytest.raises(TranslationDiagnostic, match="enumeration.*'Shape'"):
        _translate(tmp_path, source, backend)
