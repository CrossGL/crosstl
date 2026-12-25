"""An unsigned literal stored in an int is converted in GLSL output, which has no such implicit conversion."""

import pytest

import crosstl
from tools.coverage import validators

CASES = {
    "variable": ("int x = 2u; o[0] = x;", "int x = int(2u);"),
    "assignment": ("int x; x = 5u; o[0] = x;", "x = int(5u);"),
    "array": ("int k[2] = {1, 2u}; o[0] = k[1];", "int[2](1, int(2u))"),
    "nested array": (
        "int k[2][2] = {{1, 2u}, {3u, 4}}; o[0] = k[1][0];",
        "int[2][2](int[2](1, int(2u)), int[2](int(3u), 4))",
    ),
    "structure": ("S s = {1u, 2}; o[0] = s.a;", "S(int(1u), 2)"),
    "member": ("S s; s.a = 7u; o[0] = s.a;", "s.a = int(7u);"),
    "argument": ("o[0] = twice(9u);", "twice(int(9u))"),
    "return": ("o[0] = twice(1);", "return int(3u);"),
    "module": ("o[0] = m[1];", "const int m[2] = int[2](1, int(2u));"),
}


@pytest.mark.parametrize("case", CASES)
def test_unsigned_literals_are_converted_to_int(tmp_path, case):
    body, expected = CASES[case]
    path = tmp_path / "program.cgl"
    path.write_text(
        f"""shader X {{
            struct S {{ int a; uint b; }};
            const int m[2] = {{1, 2u}};
            int twice(int v) {{ if (v > 4) {{ return 3u; }} return v * 2; }}
            RWStructuredBuffer<int> o @binding(0);
            compute {{ layout(local_size_x = 1) in; void main() {{ {body} }} }}
        }}""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert expected in code
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log


def test_unsigned_literals_in_other_types_stay_implicit(tmp_path):
    path = tmp_path / "program.cgl"
    path.write_text(
        """shader X { RWStructuredBuffer<float> o @binding(0);
        compute { layout(local_size_x = 1) in; void main() { uint u = 2u; float f = 3u; o[0] = f + float(u); } } }""",
        encoding="utf-8",
    )
    code = crosstl.translate(str(path), backend="opengl", format_output=False)
    assert "uint u = 2u;" in code and "float f = 3u;" in code
