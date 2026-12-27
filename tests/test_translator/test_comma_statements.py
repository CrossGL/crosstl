"""The comma operator in statements and in loop headers translates to every target (#2264)."""

import re

import pytest

import crosstl

TARGETS = "metal directx opengl wgsl vulkan slang cuda hip rust mojo".split()

SHADER = """
shader P {
    float two(int i) { int j = i; return (j++, float(j)); }
    compute {
        buffer float data[];
        void main() { int a = 1, b = 2; %s data[0] = float(a * 10 + b); }
    }
}
"""

STATEMENTS = {
    "assignments": "a = 3, b = 4;",
    "assigned value": "a = (b += 1, a + b);",
    "initializer": "int c = (a++, a * 2); b = c;",
    "branch without braces": "if (a > 0) a = 7, b = 8; else a = 9, b = 1;",
    "loop body without braces": "for (int i = 0; i < 2; i++) a++, b++;",
    "switch": "switch (a) { case 1: a = 2, b = 3; break; default: a = 5, b = 6; }",
    "declarators": "for (int i = 0, j = 5; i < j; i++, j--) { a += i * j; }",
    "initializer list": (
        "int i; int j; for (i = 0, j = 5; i < j; i++, j--) { a += i * j; }"
    ),
}

METAL = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device float* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    float acc = 0;
    for (int i = 0, j = 0; i < 4; ++i, j += 2) { acc += i * j; }
    int a, b;
    for (a = 0, b = 5; a < b; ++a, --b) { acc += a * b; }
    a = 1, b = 2;
    out[gid] = acc + a + b;
}
"""


def _translate(tmp_path, source, backend, name="probe.cgl"):
    path = tmp_path / name
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", TARGETS)
@pytest.mark.parametrize("statement", list(STATEMENTS.values()), ids=list(STATEMENTS))
def test_comma_operators_translate(tmp_path, backend, statement):
    code = _translate(tmp_path, SHADER % statement, backend)
    assert "Node(" not in code


@pytest.mark.parametrize("backend", TARGETS)
def test_imported_loop_headers_translate(tmp_path, backend):
    code = _translate(tmp_path, METAL, backend, "probe.metal")
    assert "Node(" not in code and "['" not in code


def _in_order(code, *patterns):
    position = 0
    for pattern in patterns:
        match = re.compile(pattern).search(code, position)
        assert match, (pattern, code)
        position = match.end()


@pytest.mark.parametrize("backend", ["rust", "mojo"])
def test_the_operands_run_in_order(tmp_path, backend):
    code = _translate(tmp_path, SHADER % "a = (b += 1, a + b);", backend)
    _in_order(code, r"j \+= 1", r"return")
    _in_order(code, r"\bb \+= 1", r"\ba = \(a \+ b\)")


@pytest.mark.parametrize("backend", ["rust", "mojo"])
def test_both_assignments_stay_in_their_branch(tmp_path, backend):
    code = _translate(
        tmp_path, SHADER % "if (a > 0) a = 7, b = 8; else a = 9, b = 1;", backend
    )
    _in_order(code, r"\bif\b", r"a = 7", r"b = 8", r"else", r"a = 9", r"b = 1")


@pytest.mark.parametrize("backend", ["rust", "mojo"])
def test_an_indexed_place_is_computed_after_the_operands(tmp_path, backend):
    """C++17 [expr.ass]/1 orders the right operand of an assignment before the left one, and so does Rust."""
    code = _translate(tmp_path, SHADER % "data[a] = (a++, 1.0);", backend)
    if backend == "mojo":
        _in_order(code, r"\ba \+= 1\n", r"data\[Int\(a\)\] = 1\.0")
    else:
        _in_order(code, r"data\[a as usize\] = \{", r"\ba \+= 1", r"1\.0")
