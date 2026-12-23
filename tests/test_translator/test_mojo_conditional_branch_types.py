"""Both values of Mojo's ``a if c else b`` have the common type of CrossGL's ``c ? a : b``.

C and GLSL convert the two operands to one type. Mojo needs them to have it: ``g if c else Int32(0)`` with a
``Float32`` ``g`` does not compile.
"""

from __future__ import annotations

import subprocess

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """
RWStructuredBuffer<uint> r : register(u0);
RWStructuredBuffer<int> n : register(u1);
RWStructuredBuffer<float> f : register(u2);
uint pick(bool c, int m, uint x) { return c ? m : x; }
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    int m = n[id.x];
    uint x = r[id.x];
    float g = f[id.x];
    bool c = m > 1;
    BODY
}
"""
# A statement and its conditional expression in Mojo.
STATEMENTS = [
    ("f[0] = c ? g : 0;", "(g if c else Float32(0))"),
    ("f[0] = c ? -1 : g;", "(Float32((-1)) if c else g)"),
    ("f[0] = c ? 1.0 : 2;", "(Float32(1.0) if c else Float32(2))"),
    ("f[0] = c ? m : 2.5;", "(Float32(m) if c else Float32(2.5))"),
    ("f[0] = g * (c ? m : 2.5);", "(g * (Float32(m) if c else Float32(2.5)))"),
    ("f[0] = max(c ? m : 1.5, g);", "max((Float32(m) if c else Float32(1.5)), g)"),
    ("r[0] = c ? m : 9;", "(UInt32(m) if c else UInt32(9))"),
    ("r[0] = c ? 1u : 2;", "(UInt32(1) if c else UInt32(2))"),
    ("r[0] = c ? x : -1;", "(x if c else UInt32(Int32((-1))))"),
    ("bool big = (c ? m : x) > 3;", "((UInt32(m) if c else x) > 3)"),
    ("r[0] = pick(c, m, x);", "return (UInt32(m) if c else x)"),
    ("n[0] = c ? x : m;", "(Int32(x) if c else m)"),
    # The common type is float, whose value the assignment truncates.
    ("n[0] = c ? m : 2.5;", "(Int32(Float32(m)) if c else Int32(Float32(2.5)))"),
    ("float h = c ? 1 : g;", "var h: Float32 = (Float32(1) if c else g)"),
]


def translate(tmp_path, body):
    path = tmp_path / "probe.hlsl"
    path.write_text(SOURCE.replace("BODY", body), encoding="utf-8")
    return crosstl.translate(str(path), backend="mojo", format_output=False)


@pytest.mark.parametrize("statement, expected", STATEMENTS)
def test_the_branches_have_one_type(tmp_path, statement, expected):
    assert expected in translate(tmp_path, statement)


def test_the_conditionals_compile_with_mojo(tmp_path):
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo compiler not installed")
    code = translate(tmp_path, "\n".join(statement for statement, _ in STATEMENTS))
    (tmp_path / "out.mojo").write_text(code, encoding="utf-8")
    done = subprocess.run(
        [*mojo, "build", "--emit", "object", "-o", "out.o", "out.mojo"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr + code
