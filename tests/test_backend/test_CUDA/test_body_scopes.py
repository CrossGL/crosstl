"""Names that a branch or a loop of a CUDA or HIP function declares end with its body."""

import pytest

import crosstl
from tests.test_translator.test_cuda_hip_matrix_helpers import run_on_host

PROGRAM = """
enum E { Z, A = 5 };
extern "C" __global__ void k(int* o, int n) { %s }
"""
CALLER = """
float* o;
void compute_main() { int v[2] = {0, 0}; k(v, 11); o[0] = v[0]; o[1] = v[1]; }
"""
INNER = "constexpr int N = 5; o[1] = N;"
ARRAY = "constexpr int N = 3; %s int a[N] = {1, 2, 3}; o[0] = sizeof(a) / sizeof(int);"
ALIAS = "typedef int T; int s = 7; %s T u = s; u++; o[0] = s;"
REFERENCE = "typedef int& T; T t = s; t++; o[1] = s;"
VECTOR = "float3 v = make_float3(4, 5, 6); %s o[0] = (int)v.x;"
SCALAR = "float1 v = make_float1(2); o[1] = (int)v.x;"
BODIES = {
    "if": "if (n > 0) { %s }",
    "else": "if (n < 0) { o[1] = 9; } else { %s }",
    "else if": "if (n < 0) { o[1] = 9; } else if (n > 3) { %s }",
    "for": "for (int i = 0; i < 1; i++) { %s }",
    "while": "int i = 0; while (i < 1) { i++; %s }",
    "do": "int i = 0; do { i++; %s } while (i < 1);",
    "switch": "switch (n) { default: { %s } }",
    "block": "{ %s }",
}


@pytest.fixture(params=["cu", "hip"])
def results(request, tmp_path):
    def run(body, target):
        path = tmp_path / f"program.{request.param}"
        path.write_text(PROGRAM % body, encoding="utf-8")
        code = crosstl.translate(str(path), backend=target, format_output=False)
        return run_on_host(tmp_path, code + CALLER, {"o": [0, 0]})["o"]

    return run


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("body", BODIES.values(), ids=list(BODIES))
@pytest.mark.parametrize(
    "outer, inner, expected",
    [(ARRAY, INNER, [3, 5]), (ALIAS, REFERENCE, [8, 8]), (VECTOR, SCALAR, [4, 2])],
    ids=["constant", "alias", "vector"],
)
def test_a_declaration_ends_with_its_body(
    results, target, body, outer, inner, expected
):
    assert results(outer % (body % inner), target) == expected


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "body, expected",
    [
        ("for (int A = 0; A < 3; A++) { o[0] += A; } o[1] = A;", [3, 5]),
        ("for (int A = 0; A < 3; A++) o[0] += A; o[1] = A;", [3, 5]),
        ("int a[2] = {1, 2}; for (int A : a) { o[0] += A; } o[1] = A;", [3, 5]),
        ("if (n > 0) { int A = 2; o[0] = A; } o[1] = A;", [2, 5]),
        ("while (o[0] < 2) { int A = 2; o[0] = A; } o[1] = A;", [2, 5]),
        ("switch (n) { case 11: int A; A = 2; o[0] = A; } o[1] = A;", [2, 5]),
        ("int s = A; { int A = 2; s += A; } o[0] = s; o[1] = A;", [7, 5]),
    ],
)
def test_a_variable_hides_an_enumerator_in_its_body(results, target, body, expected):
    assert results(body, target) == expected


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize(
    "body, expected",
    [
        (
            "if (o[0] == 0) { float3 v = make_float3(1, 2, 3); o[1] += (int)v.x; } "
            "for (float3 v : wide) o[0] += (int)v.x;",
            [9, 5],
        ),
        ("for (float3& v : wide) { v.y += 1; o[0] += (int)v.y; }", [11, 4]),
        ("for (auto v : wide) o[0] += (int)v.z;", [11, 4]),
        ("for (float1 v : narrow) o[0] += (int)v.x;", [12, 4]),
        (
            "for (float3 v : wide) { for (float1 v : narrow) o[0] += (int)v.x; o[1] += (int)v.z; }",
            [12, 11],
        ),
    ],
)
def test_the_variable_of_a_range_loop_has_its_own_type(results, target, body, expected):
    body = (
        "float1 v = make_float1(4); o[1] = (int)v.x; float3 wide[1] = {make_float3(5, 6, 7)}; "
        f"float1 narrow[2] = {{make_float1(3), make_float1(5)}}; {body} o[0] += (int)v.x;"
    )
    assert results(body, target) == expected


@pytest.mark.parametrize("target", ["cuda", "hip"])
def test_a_range_loop_can_reuse_the_name_of_a_wide_vector(results, target):
    body = (
        "float3 v = make_float3(1, 2, 3); float1 a[2] = {make_float1(5), make_float1(6)}; "
        "for (float1 v : a) o[0] += (int)v.x; o[1] = (int)v.y;"
    )
    assert results(body, target) == [11, 2]


@pytest.mark.parametrize("extension", ["cu", "hip"])
def test_a_scoped_enumeration_reads_its_own_enumerators(tmp_path, extension):
    path = tmp_path / f"program.{extension}"
    path.write_text(
        "enum { B = 1 };\nenum class E { B = 35, A = B + 3 };\n"
        "__global__ void k(int* o) { o[0] = (int)E::A + B; }",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "const int E_A = 38;" in code
    assert "anonymous_enum_0_B" in code
