"""Conditional and comma operands of Mojo output whose side effects need statements of their own."""

import re

import crosstl

HEADER = """#include <metal_stdlib>
using namespace metal;
int bump(thread int& a) { a += 1; return a; }
"""


def _kernel(tmp_path, body):
    path = tmp_path / "kernel.metal"
    path.write_text(
        HEADER
        + f"kernel void k(device int* n [[buffer(0)]]) {{ int a = 1, b = 2; {body} }}"
    )
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    code = code[code.index("def k(") :].replace("Int(0)", "0")
    return re.sub(r"__cgl_(increment|sequenced)_\d+", r"\1", code)


def test_the_operands_of_a_conditional_run_in_their_own_branch(tmp_path):
    code = _kernel(tmp_path, "int c = n[0] > 0 ? a++ : --b; n[0] = c;")
    assert """    var sequenced: Int32
    if (n[0] > 0):
        var increment: Int32 = a
        a += 1
        sequenced = increment
    else:
        b -= 1
        var increment: Int32 = b
        sequenced = increment
    var c: Int32 = sequenced
""" in code


def test_the_right_operand_of_a_logical_operator_runs_only_when_needed(tmp_path):
    code = _kernel(tmp_path, "if (n[0] > 0 && a++ > 1) n[0] = a;")
    assert """    var sequenced: Bool = (n[0] > 0)
    if sequenced:
        var increment: Int32 = a
        a += 1
        sequenced = (increment > 1)
    if sequenced:
""" in code
    code = _kernel(tmp_path, "while (a > 9 || (b = a) < 5) a++; n[0] = b;")
    assert """        var sequenced: Bool = (a > 9)
        if not sequenced:
            b = a
            sequenced = (b < 5)
        if not (sequenced):
            break
""" in code


def test_operands_without_statements_stay_expressions(tmp_path):
    code = _kernel(tmp_path, "n[0] = (a > 0 && bump(b) > 3) ? bump(a) : a + b;")
    assert "sequenced" not in code
    assert "((a > 0) and (bump(b) > 3))" in code


def test_comma_operands_run_in_order(tmp_path):
    code = _kernel(tmp_path, "float f = (a++, b += a, float(b)); n[0] = int(f);")
    assert """    a += 1
    b += a
    var f: Float32 = Float32(b)
""" in code
