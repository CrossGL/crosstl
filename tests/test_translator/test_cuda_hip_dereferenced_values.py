"""CUDA and HIP output treat ``*p`` and ``p->yx`` like ``p[0]`` and ``p[0].yx`` (#6366)."""

import re
import shutil
import subprocess

import pytest

import crosstl

from .test_cuda_hip_matrix_helpers import HOST

PARAMETERS = (
    "__global float *f, __global int *o, __global const int *n, "
    "__global const float2 *p, __global const float2 *q"
)
MAIN = """
#include <algorithm>
using std::max; using std::min; using std::abs;
PROGRAM
int main() {
    float f[4] = {}; int o[1] = {};
    const int n[] = {16777217, -16777219};
    const float2 p[] = {{1, 2}, {3, 4}}, q[] = {{10, 20}};
    run(f, o, const_cast<int *>(n), const_cast<float2 *>(p), const_cast<float2 *>(q));
    for (float value : f) { printf("%g ", value); }
    printf("%d", o[0]);
}
"""
HELPERS = """
float2 through(__private float2 *a, __private int *k) {
    a->yx = *a * 2.0f;
    *a += (float2)(1.0f, 1.0f);
    return a->yx + (float2)((float)max(*k, 3), 0.0f);
}
"""
# The statements, and what they leave in ``f`` and ``o``.
KERNELS = {
    "max": ("o[0] = max(*n, 3);", [], [16777217]),
    "abs": ("o[0] = abs(*(n + 1));", [], [16777219]),
    "offset_first": ("o[0] = min(*(1 + n), 3);", [], [-16777219]),
    "address": ("o[0] = max(*&n[0], 3);", [], [16777217]),
    "add": ("float2 r = *p + *q; f[0] = r.x; f[1] = r.y;", [11, 22], []),
    "scale": ("float2 r = *(p + 1) * 2.0f; f[0] = r.x; f[1] = r.y;", [6, 8], []),
    "dot": ("f[0] = dot(*p, *q);", [50], []),
    "arrow": ("float2 r = p->yx; f[0] = r.x; f[1] = r.y;", [2, 1], []),
    "value": ("float2 r = (*p).yx; f[0] = r.x; f[1] = r.y;", [2, 1], []),
    "arrow_offset": ("float2 r = (p + 1)->yx; f[0] = r.x; f[1] = r.y;", [4, 3], []),
    "component": ("f[0] = max(p->y, 1.5f);", [2], []),
    "pointer": (
        "__global const float2 *t = p + 1; float2 r = *t + t->yx; f[0] = r.x;",
        [7],
        [],
    ),
    "parameter": (
        "float2 a = *p; int k = *n - 16777213; float2 r = through(&a, &k);"
        "f[0] = r.x; f[1] = r.y; f[2] = a.x; f[3] = a.y;",
        [7, 5, 5, 3],
        [],
    ),
}


def run(tmp_path, code):
    """What the kernel leaves in ``f`` and ``o``."""
    compiler = shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
        pytest.skip("no C++ compiler is installed")
    program = re.sub(r"^#include .*$", "", code, flags=re.MULTILINE)
    source, binary = tmp_path / "host.cpp", tmp_path / "host"
    source.write_text(HOST + MAIN.replace("PROGRAM", program), encoding="utf-8")
    command = [compiler, "-std=c++17", str(source), "-o", str(binary)]
    build = subprocess.run(command, capture_output=True, text=True)
    assert build.returncode == 0, build.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=True)
    return [float(value) for value in result.stdout.split()]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", KERNELS)
def test_dereferenced_values_have_the_type_they_point_to(tmp_path, name, backend):
    statements, floats, integers = KERNELS[name]
    path = tmp_path / "kernel.cl"
    path.write_text(f"{HELPERS}__kernel void run({PARAMETERS}) {{ {statements} }}")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    floats = floats + [0] * (4 - len(floats))
    assert run(tmp_path, code) == floats + (integers or [0])


# The destination, and which of the two vectors it writes to.
MOVING_TARGETS = {
    "dereference": ("(*t++).yx", 0),
    "offset": ("(t + i++)->yx", 0),
    "arrow": ("(t++)->yx", 0),
    "back": ("(*t--).yx", 0),
    "before": ("(++t)->yx", 1),
    "dereference_before": ("(*++t).yx", 1),
    "index": ("t[i++].yx", 0),
}


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("operator", ["=", "+=", "*="])
@pytest.mark.parametrize("name", MOVING_TARGETS)
def test_swizzle_target_moves_the_pointer_once(tmp_path, name, operator, backend):
    target, written = MOVING_TARGETS[name]
    path = tmp_path / "kernel.cl"
    path.write_text(
        f"__kernel void run({PARAMETERS}) {{ float2 a[4]; int i = 0;"
        " a[0] = (float2)(9, 9); a[1] = (float2)(1, 2);"
        " a[2] = (float2)(3, 4); a[3] = (float2)(9, 9);"
        f" __private float2 *t = a + 1; {target} {operator} (float2)(5, 6);"
        " f[0] = a[1].x; f[1] = a[1].y; f[2] = a[2].x; f[3] = a[2].y;"
        " o[0] = (int)(t - a) - 1 + i;"
        " if (a[0].x + a[0].y + a[3].x + a[3].y != 36.0f) { o[0] = 99; } }"
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    vectors = [[1, 2], [3, 4]]
    x, y = vectors[written]
    vectors[written] = {
        "=": [6, 5],
        "+=": [x + 6, y + 5],
        "*=": [x * 6, y * 5],
    }[operator]
    moved = -1 if name == "back" else 1
    assert run(tmp_path, code) == vectors[0] + vectors[1] + [moved]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("operator", ["=", "+="])
@pytest.mark.parametrize("name", MOVING_TARGETS)
def test_value_of_a_swizzle_assignment_moves_the_pointer_once(
    tmp_path, name, operator, backend
):
    target, written = MOVING_TARGETS[name]
    path = tmp_path / "kernel.cl"
    path.write_text(
        f"__kernel void run({PARAMETERS}) {{ float2 a[4]; int i = 0;"
        " a[1] = (float2)(1, 2); a[2] = (float2)(3, 4); __private float2 *t = a + 1;"
        f" float2 r = ({target} {operator} (float2)(5, 6));"
        f" f[0] = a[{written + 1}].x; f[1] = a[{written + 1}].y; f[2] = r.x; f[3] = r.y;"
        " o[0] = (int)(t - a) - 1 + i; }"
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    x, y = [[1, 2], [3, 4]][written] if operator == "+=" else [0, 0]
    moved = -1 if name == "back" else 1
    assert run(tmp_path, code) == [x + 6, y + 5, y + 5, x + 6, moved]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_value_read_through_a_moving_pointer(tmp_path, backend):
    path = tmp_path / "kernel.cl"
    path.write_text(
        f"__kernel void run({PARAMETERS}) {{ __global const float2 *t = p;"
        " float2 r = (t++)->yx; f[0] = r.x; f[1] = r.y; o[0] = (int)(t - p); }"
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert run(tmp_path, code) == [2, 1, 0, 0, 1]


@pytest.mark.parametrize("backend", ["cuda", "hip"])
def test_members_of_a_structure_keep_the_arrow(tmp_path, backend):
    path = tmp_path / "kernel.cl"
    path.write_text(
        "typedef struct { int count; float2 at; } S;\n"
        "__kernel void run(__global int *o, __global float *f, __global const S *s) {"
        " o[0] = max(s->count, 3); float2 r = s->at.yx; f[0] = r.x; }"
    )
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    assert "o[0] = max(s->count, 3);" in code
    assert re.search(r"_yx\(\(?s->at\)?\)", code)
