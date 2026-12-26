"""Operands of different widths meet in the wider integer in OpenCL C output, as C's conversions have it."""

import pytest

import crosstl


@pytest.mark.parametrize(
    "expression, expected",
    [
        ("l * d", "(l * ((long)(d)))"),
        ("l + v", "(l + ((long)(v)))"),
        ("l % v", "(l % ((long)(v)))"),
        ("l * m", "(((ulong)(l)) * m)"),
        ("a * v", "(((uint)(a)) * v)"),
        ("d + v", "(((uint)(d)) + v)"),
    ],
)
def test_the_wider_integer_decides(tmp_path, expression, expected):
    path = tmp_path / "k.cu"
    path.write_text(
        "__global__ void k(long long* o, unsigned long long* p, int* q) {"
        " long long l = o[1]; unsigned long long m = p[1]; int a = q[1];"
        " unsigned v = q[2]; unsigned char d = q[3];"
        f" o[0] = {expression}; }}"
    )
    assert expected in crosstl.translate(str(path), backend="opencl")
