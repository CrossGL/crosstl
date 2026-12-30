"""The order of index and value where an assignment is a part of an expression or of a loop's header.

HLSL evaluates the value of ``s[i] = pick(i)`` first and the subscripts of ``n[i][j]`` from the last to the first. GLSL
evaluates the subscripts first, from the first to the last. The expected orders were checked with DXC and slangc.
"""

import re

import pytest

import crosstl
from tests.test_translator import test_cuda_hip_matrix_helpers as host

BODY = """
int g = 0;
int pick(inout int k) { k = k + 1; return 5; }
int bump() { g = g + 1; return 7; }
MAIN {
    int i = 0;
    int s[4]; s[0] = 0; s[1] = 1; s[2] = 2; s[3] = 3;
    int n[2][2]; n[0][0] = 10; n[0][1] = 11; n[1][0] = 12; n[1][1] = 13;
    STATEMENT
    float r0 = float(s[0]); float r1 = float(s[1]); float r2 = float(s[2]); float r3 = float(s[3]);
    float r4 = float(n[0][0]); float r5 = float(n[0][1]); float r6 = float(n[1][0]); float r7 = float(n[1][1]);
    o[0] = r0; o[1] = r1; o[2] = r2; o[3] = r3; o[4] = r4; o[5] = r5; o[6] = r6; o[7] = r7;
}
"""
GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data { float o[]; };
""" + BODY.replace("MAIN", "void main()")
HLSL = "RWStructuredBuffer<float> o : register(u0);" + BODY.replace(
    "int g", "static int g"
).replace("MAIN", "[numthreads(1, 1, 1)] void main()")

# A value that is a call or a place that is an element, kept in a local, and the local's use.
VALUE_FIRST = r"(\w+) = pick\(&?i\)\)?[,;]\s*\(?s\[i\] = \1\b"
INDEX_FIRST = r"(\w+) = i\)?[,;]\s*(?:int q = )?\(?s\[\1\] = pick\(&?i\)"
PLACES = {
    "initial value": "int q = (s[i] = pick(i)); s[3] = q;",
    "chained": "s[3] = s[i] = pick(i);",
    "argument": "s[3] = abs(s[i] = pick(i));",
    "loop initializer": "for (s[i] = pick(i); i < 3; i++) { s[3] += 1; }",
    "loop update": "for (int j = 0; j < 2; j++, s[i] = pick(i)) { s[3] += 1; }",
    "while": "while ((s[i] = pick(i)) < 1) { s[3] = 9; }",
    "do while": "do { s[3] = 9; } while ((s[i] = pick(i)) < 1);",
    "if": "if ((s[i] = pick(i)) > 1) { s[3] = 9; }",
    "else if": "if (i > 0) { s[3] = 1; } else if ((s[i] = pick(i)) > 1) { s[3] = 9; }",
    "branch of ?:": "int q = i == 0 ? (s[i] = pick(i)) : 3; s[3] = q;",
    "case": "switch (i) { case 0: s[3] = s[i] = pick(i); break; default: s[1] = 9; }",
}


def translate(tmp_path, language, statement, target):
    source = GLSL if language == "glsl" else HLSL
    path = tmp_path / ("program.comp" if language == "glsl" else "program.hlsl")
    path.write_text(source.replace("STATEMENT", statement), encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ["opengl", "wgsl"])
@pytest.mark.parametrize("place", PLACES)
def test_hlsl_evaluates_the_value_first(tmp_path, place, target):
    assert re.search(
        VALUE_FIRST, translate(tmp_path, "hlsl", PLACES[place], target)
    ), place


@pytest.mark.parametrize("target", ["directx", "metal"])
@pytest.mark.parametrize("place", PLACES)
def test_glsl_evaluates_the_index_first(tmp_path, place, target):
    code = translate(tmp_path, "glsl", PLACES[place], target)
    assert re.search(INDEX_FIRST, code), place


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("language, target", [("hlsl", "directx"), ("glsl", "opengl")])
def test_the_same_order_needs_no_local(tmp_path, place, language, target):
    assert "s[i] = pick(i)" in translate(tmp_path, language, PLACES[place], target)


@pytest.mark.parametrize("target", ["directx", "metal", "opencl"])
@pytest.mark.parametrize(
    "statement, stored",
    [
        ("s[i] += pick(i);", r"(\w+) = pick\(&?i\);\s*s\[i\] = .*\b\1\b"),
        ("s[3] = (s[i] += pick(i));", r"(\w+) = pick\(&?i\)\).*s\[i\] = .*\b\1\b"),
        ("s[3] = (g += bump());", r"(\w+) = bump\(.*?\)\).*\bg = .*\b\1\b"),
    ],
)
def test_signed_compound_assignments_read_the_target_after_the_value(
    tmp_path, statement, stored, target
):
    assert re.search(stored, translate(tmp_path, "hlsl", statement, target))


def test_floating_point_compound_assignments_stay_as_they_are(tmp_path):
    statement = "float f[2]; f[0] = 0.0; f[1] = 0.0; f[i] += pick(i); s[0] = int(f[0]);"
    assert "f[i] += pick(i)" in translate(tmp_path, "hlsl", statement, "directx")


# The statement, and the elements it changes from HLSL and from GLSL: s has the positions 0 to 3, and n 4 to 7.
RESULTS = [
    ("s[3] = s[i] = pick(i);", {1: 5, 3: 5}, {0: 5, 3: 5}),
    (
        "for (int j = 0; j < 2; j++, s[i] = pick(i)) { }",
        {1: 5, 2: 5},
        {0: 5, 1: 5},
    ),
    ("while ((s[i] = pick(i)) < 1) { }", {1: 5}, {0: 5}),
    ("s[3] = (s[i] += pick(i));", {1: 6, 3: 6}, {0: 5, 3: 5}),
    ("n[i][i++] = 5;", {6: 5}, {4: 5}),
    ("n[i++][i] = 5;", {4: 5}, {5: 5}),
    ("n[i][pick(i) - 4] = i;", {7: 0}, {5: 1}),
    ("s[3] = (n[i][i++] = 5);", {3: 5, 6: 5}, {3: 5, 4: 5}),
    ("for (int j = 0; j < 1; j++, n[i][i++] = 5) { }", {6: 5}, {4: 5}),
]


@pytest.mark.parametrize("target", ["cuda", "hip"])
@pytest.mark.parametrize("language", ["hlsl", "glsl"])
@pytest.mark.parametrize("statement, hlsl, glsl", RESULTS)
def test_the_compiled_kernel_stores_what_the_source_stores(
    tmp_path, statement, hlsl, glsl, language, target
):
    code = translate(tmp_path, language, statement, target)
    changed = hlsl if language == "hlsl" else glsl
    expected = [0, 1, 2, 3, 10, 11, 12, 13]
    for position, value in changed.items():
        expected[position] = value
    name = "o" if language == "hlsl" else "data.o"
    assert host.run_on_host(tmp_path, code, {name: [0.0] * 8})[name] == expected


@pytest.mark.parametrize("target", ["opengl", "wgsl", "metal", "slang"])
def test_dependent_hlsl_subscripts_are_evaluated_from_the_last(tmp_path, target):
    code = translate(tmp_path, "hlsl", "n[i][pick(i) - 4] = 5;", target)
    last = re.search(r"(\w+)(?:: i32)? = [^;]*pick\(&?i\)[^;]*;", code)
    first = re.search(r"(\w+)(?:: i32)? = i;", code[last.end() :])
    assert f"n[{first.group(1)}][{last.group(1)}] = 5" in code[last.end() :]


@pytest.mark.parametrize("target", ["directx", "wgsl", "slang"])
def test_dependent_glsl_subscripts_are_evaluated_from_the_first(tmp_path, target):
    code = translate(tmp_path, "glsl", "n[i][pick(i) - 4] = 5;", target)
    first = re.search(r"(\w+)(?:: i32)? = i;", code)
    last = re.search(r"(\w+)(?:: i32)? = [^;]*pick\(&?i\)[^;]*;", code[first.end() :])
    assert f"n[{first.group(1)}][{last.group(1)}] = 5" in code[first.end() :]


def test_independent_subscripts_need_no_local(tmp_path):
    code = translate(tmp_path, "hlsl", "int j = 1; n[i][j] = pick(g);", "opengl")
    assert "n[i][j] = pick(g)" in code
