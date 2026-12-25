"""Arrays of arrays whose elements a pointer walks have one length in targets without pointers."""

import pytest

import crosstl
from crosstl.translator.semantics import WalkedArrayError
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values

HEADER = "#include <metal_stdlib>\nusing namespace metal;\n"
KERNEL = (
    "kernel void k(device float* out [[buffer(0)]], uint i [[thread_position_in_grid]]) {\n"
    "%s\n}\n"
)
FILL = """static void fill(int n, thread float (*r)[3]) {
  for (int t = 0; t < 2; ++t) for (int e = 0; e < 3; ++e) r[t][e] = n + 10 * t + e;
}
"""
MEMBER = "struct S { int q; float m[2][3]; };\n"

# The declarations before the kernel, its body, and the value of each of four invocations.
PROGRAMS = {
    "a helper writes the rows": (
        FILL,
        "float b[2][3]; fill(i, b); out[i] = b[1][2] + 100 * b[0][1];",
        lambda i: (i + 12) + 100 * (i + 1),
    ),
    "a helper passes them on": (
        FILL
        + "static void both(int n, thread float (*r)[3]) { fill(n + 1, r); r[1][0] = 7; }\n",
        "float b[2][3]; both(i, b); out[i] = b[1][2] + 100 * b[0][1] + b[1][0];",
        lambda i: (i + 13) + 100 * (i + 2) + 7,
    ),
    "shared memory": (
        "static float at(threadgroup float (*r)[3], int t, int e) { return r[t][e]; }\n",
        "threadgroup float b[2][3]; for (int t = 0; t < 6; ++t) b[t / 3][t % 3] = i + t;\n"
        "out[i] = at(b, 1, 2) + 100 * at(b, 0, 1);",
        lambda i: (i + 5) + 100 * (i + 1),
    ),
    "a table": (
        "constant float table[2][3] = {{1, 2, 3}, {4, 5, 6}};\n"
        "static float at(constant float (*r)[3], int t, int e) { return r[t][e]; }\n",
        "out[i] = at(table, 1, i % 3) + 10 * at(table, 0, 1);",
        lambda i: 4 + i % 3 + 20,
    ),
    "later rows": (
        FILL.replace("t < 2", "t < 1"),
        "float b[3][3] = {{0}}; int n = 1; fill(i, &b[n]); fill(i + 3, b + 3 - n);\n"
        "out[i] = b[1][2] + 100 * b[2][1] + b[0][2];",
        lambda i: (i + 2) + 100 * (i + 4),
    ),
    "one plane of three dimensions": (
        FILL,
        "float b[2][2][3]; fill(i, b[0]); fill(i + 5, b[1]); out[i] = b[1][1][2] + 100 * b[0][0][1];",
        lambda i: (i + 17) + 100 * (i + 1),
    ),
    "a pointer to planes": (
        "static void fill(int n, thread float2 (*r)[2][2]) {\n"
        "  for (short t = 0; t < 2; ++t) for (short e = 0; e < 2; ++e) for (short k = 0; k < 2; ++k)\n"
        "    r[t][e][k] = float2(n + 100 * t + 10 * e + k, 0);\n}\n",
        "float2 b[2][2][2]; fill(i, b); out[i] = b[1][0][1].x + 1000 * b[0][1][0].x;",
        lambda i: (i + 101) + 1000 * (i + 10),
    ),
    "a row beside all of them": (
        FILL + "static void row(thread float* r) { r[2] += 5; }\n",
        "float b[2][3]; fill(i, b); row(b[1]); out[i] = b[1][2] + 100 * b[0][1];",
        lambda i: (i + 17) + 100 * (i + 1),
    ),
    "a reference to the array": (
        FILL
        + "static float total(const thread float (&r)[2][3]) { return r[1][2] + r[0][1]; }\n",
        "float b[2][3]; fill(i, b); out[i] = total(b);",
        lambda i: (i + 12) + (i + 1),
    ),
    "a pointer to the first element": (
        "",
        "float b[2][3]; thread float* p = &b[0][0]; for (int t = 0; t < 6; ++t) p[t] = i + t;\n"
        "out[i] = b[1][2] + 100 * b[0][1];",
        lambda i: (i + 5) + 100 * (i + 1),
    ),
    "a pointer to rows in the kernel": (
        "",
        "float b[2][3]; thread float (*p)[3] = b;\n"
        "for (int t = 0; t < 2; ++t) for (int e = 0; e < 3; ++e) p[t][e] = i + 10 * t + e;\n"
        "out[i] = b[1][2] + 100 * b[0][1];",
        lambda i: (i + 12) + 100 * (i + 1),
    ),
    "rows of structures": (
        "struct E { float x; int y; };\n"
        "static void fill(int n, thread E (*r)[2]) {\n"
        "  for (int t = 0; t < 2; ++t) for (int e = 0; e < 2; ++e) { r[t][e].x = n + t; r[t][e].y = e; }\n}\n",
        "E b[2][2]; fill(i, b); out[i] = b[1][1].x + 100 * b[0][1].y;",
        lambda i: (i + 1) + 100,
    ),
    "a member": (
        MEMBER + FILL,
        "S s; s.q = 1; fill(i, s.m); out[i] = s.m[1][2] + 100 * s.m[0][1] + s.q;",
        lambda i: (i + 12) + 100 * (i + 1) + 1,
    ),
    "members through references and pointers": (
        MEMBER
        + FILL
        + "static void inner(int n, thread S& s, thread S* p) { fill(n, s.m); fill(n + 1, p->m); }\n",
        "S s[2]; inner(i, s[0], &s[1]); S t = s[1]; t.m[0][1] += 1; out[i] = s[0].m[1][2] + 100 * t.m[0][1];",
        lambda i: (i + 12) + 100 * (i + 3),
    ),
    "an index that reads the array": (
        "static float at(thread const float* r, int n) { return r[n]; }\n",
        "int n[2][2] = {{1, 0}, {1, 1}}; float b[2][2] = {{float(i), 2}, {3, 4}};\n"
        "thread int* p = &n[0][0]; p[3] = 0;\n"
        "out[i] = b[n[0][0]][n[1][1]] + 10 * at(&b[0][0], 3);",
        lambda i: 3 + 40,
    ),
}


def translate(tmp_path, source, target):
    path = tmp_path / "kernel.metal"
    path.write_text(HEADER + source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", VALUE_TARGETS)
@pytest.mark.parametrize("name", PROGRAMS)
def test_the_rows_are_one_piece_of_memory(tmp_path, name, target):
    before, body, value = PROGRAMS[name]
    source = HEADER + before + KERNEL % body
    output = ("f", [0.0] * 4)
    values = kernel_values(tmp_path, source, target, [output], 4)[-1]
    assert list(values) == [float(value(i)) for i in range(4)]


@pytest.mark.parametrize(
    "target, declared, element",
    (
        ("opengl", "float b[6];", "b[5]"),
        ("directx", "float b[6];", "b[5]"),
        ("wgsl", "var b: array<f32, 6>;", "b[5]"),
        ("rust", "let mut b: [f32; 6]", "b[5"),
    ),
)
def test_the_array_has_one_length(tmp_path, target, declared, element):
    body = "float b[2][3]; fill(i, b); out[i] = b[1][2];"
    code = translate(tmp_path, FILL + KERNEL % body, target)
    assert declared in code
    assert element in code


def test_targets_with_pointers_keep_the_rows(tmp_path):
    body = "float b[2][3]; fill(i, b); out[i] = b[1][2];"
    code = translate(tmp_path, FILL + KERNEL % body, "cuda")
    assert "float b[2][3]" in code
    assert "&b[0][0]" in code


def test_a_pointer_that_stays_in_the_first_row_changes_nothing(tmp_path):
    body = "float b[2][3]; first(&b[0][0]); out[i] = b[1][2] + b[0][1];"
    helper = "static void first(thread float* r) { *r = 1; r[1] = 2; }\n"
    code = translate(tmp_path, helper + KERNEL % body, "opengl")
    assert "float b[2][3];" in code


@pytest.mark.parametrize("target", ("directx", "opengl", "vulkan", "wgsl", "slang"))
def test_an_array_that_needs_its_rows_is_refused(tmp_path, target):
    body = "S s = {1, {{1, 2, 3}, {4, 5, 6}}}; fill(i, s.m); out[i] = s.m[1][2];"
    with pytest.raises(WalkedArrayError) as refused:
        translate(tmp_path, MEMBER + FILL + KERNEL % body, target)
    assert refused.value.code == "project.translate.walked-array"
    assert "'m[2][3]'" in str(refused.value)
