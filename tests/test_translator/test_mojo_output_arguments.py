"""Mojo output: ``out`` and ``inout`` arguments, shared arrays as values, and overloads for other precisions."""

import re
import subprocess

import pytest

import crosstl
from tests.test_translator.test_codegen.test_mojo_codegen import find_mojo_compiler
from tools.coverage import validators

HEADER = """#version 450
layout(local_size_x = 1) in;
layout(binding = 0, std430) buffer Values { float o[]; };
"""
ARGUMENTS = HEADER + """
float two(inout float a, inout float b, float c) { a += 1.0; b *= 2.0 + c; return a * b; }
void turn(inout vec2 p, vec3 q) { p = p.yx + q.xy; }
void main() {
    float q = 2.0;
    o[0] = two(q, q, q);
    o[1] = q;
    vec3 v = vec3(1.0, 2.0, 3.0);
    turn(v.zx, v);
    o[2] = v.x;
    o[3] = v.y;
    o[4] = v.z;
    float a[2] = float[2](1.0, 4.0);
    int i = 1;
    o[5] = two(a[i], a[i], a[0] + a[1]);
    o[6] = a[1];
    mat3 m = mat3(2.0);
    turn(m[1].xy, m[0]);
    o[7] = m[1].x;
}
"""
# two(q, q, 2): 3 * 8, and the second copy is stored last. turn((3, 1), v): (1 + 1, 3 + 2).
# two(4, 4, 5): 5 * 28. turn((0, 2), (2, 0, 0)): (2 + 2, 0).
EXPECTED = [24.0, 8.0, 5.0, 2.0, 2.0, 140.0, 28.0, 4.0]

SHARED = HEADER + """
struct Item { vec2 a; int k; };
shared int values[8];
shared vec3 centre;
shared Item item;
shared mat3 frames[2];
void fill(inout int a[8]) { a[1] = 3; }
int third(int a[8]) { return a[2]; }
void bump(inout float x, inout int k) { x += 1.0; k++; }
void grow(inout vec2 a) { a += 1.0; }
void main() {
    int copy[8] = values;
    copy[2] = 4;
    values = copy;
    fill(values);
    int i = 1;
    grow(centre.xy);
    grow(item.a);
    bump(centre.z, item.k);
    bump(frames[i][2].x, item.k);
    o[0] = float(third(values) + item.k);
}
"""
PRECISIONS = """#version 450
#extension GL_ARB_gpu_shader_int64 : require
layout(local_size_x = 1) in;
layout(binding = 0, std430) buffer Values { float o[]; };
float f(float a) { return a; }
vec2 f(vec2 a) { return a * 2.0; }
float f(int a) { return 1.0; }
void main() {
    dvec3 v = dvec3(o[0]);
    double d = dot(v, v) + length(v) + distance(v, v * 2.0LF);
    dvec3 r = reflect(v, normalize(v)) + refract(v, v, 0.5LF) + cross(v, v) + step(v, v);
    int n = 1;
    int before = n++ + --n;
    o[0] = float(d + r.x) + normalize(vec3(1.0)).x;
    o[n] = f(1.0) + f(vec2(1.0)).x + f(2) + float(before);
}
"""
SOURCES = {"arguments": ARGUMENTS, "shared": SHARED, "precisions": PRECISIONS}


def _translate(tmp_path, source):
    path = tmp_path / "kernel.comp"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="mojo", format_output=False)


@pytest.mark.parametrize("name", sorted(SOURCES))
def test_mojo_output_compiles(tmp_path, name):
    if not validators.available("mojo"):
        pytest.skip("mojo is not installed")
    verdict = validators.validate(
        "mojo", _translate(tmp_path, SOURCES[name]), "compute"
    )
    assert verdict.accepted, verdict.log


def test_copied_arguments_have_their_glsl_values(tmp_path):
    code = _translate(tmp_path, ARGUMENTS)
    # Separate variables, members and elements are passed by reference, without a function of their own.
    assert "two_copied(q, q)" in code
    mojo = find_mojo_compiler()
    if mojo is None:
        pytest.skip("mojo is not installed")
    kernel = re.search(
        r"def (\w+)\(\w+: UnsafePointer\[Float32, MutAnyOrigin\]\)", code
    )
    program = tmp_path / "kernel.mojo"
    program.write_text(
        code + "\ndef main() raises:\n"
        "    var p = alloc[Float32](8)\n"
        f"    {kernel.group(1)}(p.unsafe_origin_cast[MutAnyOrigin]())\n"
        "    for i in range(8):\n"
        "        print(p[i])\n",
        encoding="utf-8",
    )
    ran = subprocess.run(
        [mojo, "run", str(program)], capture_output=True, text=True, check=False
    )
    assert ran.returncode == 0, ran.stderr
    assert [float(line) for line in ran.stdout.split()] == EXPECTED


def test_distinct_elements_stay_references(tmp_path):
    source = HEADER + """
void two(inout float a, inout float b) { a += b; b = 1.0; }
void main() {
    float a[2] = float[2](1.0, 2.0);
    two(a[0], a[1]);
    two(o[1], o[2]);
    o[0] = a[0];
}
"""
    code = _translate(tmp_path, source)
    assert "two(a[0], a[1])" in code and "_copied" not in code
