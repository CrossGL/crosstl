"""Rust output keeps every condition of an ``if``/``else if`` chain.

The third ``if`` of a chain lost its first line, so the output had a branch without its condition and did not compile.
"""

import pytest

import crosstl
from tools.coverage import validators

PROGRAM = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Data {{ int data[]; }};
void main() {{
    int x = data[gl_GlobalInvocationID.x];
    int r = 0;
    {chain}
    data[gl_GlobalInvocationID.x] = r;
}}
"""


def chain(length, last):
    branches = [f"if (x == {index}) {{ r = {index + 10}; }}" for index in range(length)]
    return " else ".join([*branches, *(["{ r = 99; }"] if last else [])])


@pytest.mark.parametrize("last", [False, True], ids=["open", "closed"])
@pytest.mark.parametrize("length", [1, 2, 3, 4, 5])
def test_rust_writes_every_condition_of_a_chain(tmp_path, length, last):
    path = tmp_path / "chain.comp"
    path.write_text(PROGRAM.format(chain=chain(length, last)))
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    lines = [" ".join(line.split()) for line in code.splitlines()]
    expected = []
    for index in range(length):
        condition = f"if (x == {index}) {{"
        expected += [
            f"}} else {condition}" if index else condition,
            f"r = {index + 10};",
        ]
    expected += ["} else {", "r = 99;"] if last else []
    start = lines.index(expected[0])
    assert lines[start : start + len(expected) + 1] == [*expected, "}"]
    assert code.count("{") == code.count("}")
    if validators.available("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log


def test_rust_nests_a_chain_in_a_branch(tmp_path):
    inner = (
        "if (x == 7) { r = 1; } else if (x == 8) { r = 2; } else if (x == 9) { r = 3; }"
    )
    path = tmp_path / "chain.comp"
    outer = f"if (x > 9) {{ r = 4; }} else if (x > 6) {{ {inner} }} else if (x > 3) {{ r = 5; }} else {{ {inner} }}"
    path.write_text(PROGRAM.format(chain=outer))
    code = crosstl.translate(str(path), backend="rust", format_output=False)
    assert code.count("if (x == 9) {") == 2
    assert code.count("else if (x > 3) {") == 1
    if validators.available("rust"):
        verdict = validators.validate("rust", code, "compute")
        assert verdict.accepted, verdict.log
