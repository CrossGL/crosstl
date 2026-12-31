"""Locals without a written type that a 64-bit literal initializes, in Metal output.

``let big = 5000000000;`` became ``int big = 5000000000l;``, which keeps the lower 32 bits. The other targets declare
a 64-bit integer.
"""

import pytest

import crosstl

PROGRAM = """
shader Wide {
    compute {
        void main(RWStructuredBuffer<int64_t> values @binding(0)) {
            %s
            values[0] = int64_t(r);
        }
    }
}
"""


def translate(tmp_path, statements):
    source = tmp_path / "wide.cgl"
    source.write_text(PROGRAM % statements, encoding="utf-8")
    return crosstl.translate(str(source), backend="metal", format_output=False)


@pytest.mark.parametrize(
    "statements, declaration",
    [
        ("let r = 5000000000;", "int64_t r = 5000000000l;"),
        ("let r = -5000000000;", "int64_t r = -5000000000l;"),
        ("let r = 5ul;", "uint64_t r = 5ul;"),
        ("let r = 5000000000 + 1;", "int64_t r = 5000000000l + 1;"),
        (
            "let r = values[1] > 0 ? 5000000000 : 1;",
            "int64_t r = values[1] > 0 ? 5000000000l : 1;",
        ),
        ("let big = 5000000000;\nlet r = big + 1;", "int64_t r = big + 1;"),
        ("let r = 5;", "int r = 5;"),
        ("let r = 5u;", "uint r = 5u;"),
    ],
)
def test_declared_type_holds_the_literal(tmp_path, statements, declaration):
    assert declaration in translate(tmp_path, statements)


def test_a_double_literal_is_held_like_a_double_variable(tmp_path):
    for declared in ("let", "double"):
        code = translate(tmp_path, f"{declared} r = 1.5lf;")
        assert "uint64_t r = 4609434218613702656ul;" in code
        assert "values[0] = cgl_double_to_long(r);" in code
