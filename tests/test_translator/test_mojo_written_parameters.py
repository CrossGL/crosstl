"""A by-value parameter that a Mojo helper passes to an ``inout`` parameter is the helper's own copy.

A Mojo argument is read-only unless it is declared ``var`` or ``mut``. Only parameters that a helper assigned in a plain
statement were declared ``var``, so a helper that passed one, or a part of one, to an ``out`` or ``inout`` parameter, or
assigned one in a ``switch``, did not compile.
"""

import subprocess

import pytest

import crosstl
from tools.coverage import validators

SOURCE = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float o[]; };
struct Pair { float a; float b; };
void add(inout float a, float b) { a += b; }
float sum(vec3 v, float s, mat3 m, float a[2], Pair p, float kept) {
    add(v.y, 1.0);
    add(s, 2.0);
    add(m[1].x, 3.0);
    add(a[1], 4.0);
    add(p.b, kept);
    return v.y * 10000.0 + s * 1000.0 + m[1].x * 100.0 + a[1] * 10.0 + p.b;
}
float fraction(float x, float whole) { float part = modf(x, whole); return whole * 10.0 + part; }
float chosen(int which, float x) { switch (which) { case 1: x += 1.0; break; default: x *= 3.0; } return x; }
void main() {
    vec3 v = vec3(1.0);
    o[0] = sum(v, 1.0, mat3(1.0), float[2](1.0, 2.0), Pair(1.0, 2.0), 5.0);
    o[1] = v.y;
    o[2] = fraction(2.5, 7.0);
    o[3] = chosen(1, 5.0) * 10.0 + chosen(2, 2.0);
}
"""
HOST = """

def main() raises:
    var o = alloc[Float32](4)
    compute_main(o.unsafe_origin_cast[MutAnyOrigin]())
    print(o[0], o[1], o[2], o[3])
"""


def test_parameters_passed_to_inout_parameters_are_copies(tmp_path):
    path = tmp_path / "shader.comp"
    path.write_text(SOURCE)
    code = crosstl.translate(str(path), backend="mojo", format_output=False)
    signature = code[code.index("def sum(") :].split("\n")[0]
    assert signature.count("var ") == 5
    assert ", kept: Float32)" in signature
    assert "def fraction(x: Float32, var whole: Float32)" in code
    assert "def chosen(which: Int32, var x: Float32)" in code
    mojo = validators.command("mojo")
    if not mojo:
        pytest.skip("Mojo is not installed")
    host = tmp_path / "host.mojo"
    host.write_text(code + HOST)
    result = subprocess.run(
        [*mojo, "run", str(host)], capture_output=True, text=True, timeout=60
    )
    assert result.returncode == 0, result.stderr
    assert [float(value) for value in result.stdout.split()] == [
        *(23367.0, 1.0, 20.5, 66.0)
    ]
