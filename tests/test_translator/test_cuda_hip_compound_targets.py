"""CUDA and HIP output evaluate the target of a vector compound assignment once (#6409)."""

import pytest

import crosstl

from .test_cuda_hip_dereferenced_values import PARAMETERS, run

HELPERS = """
int next(__private int *k) { *k += 1; return *k; }
typedef struct { float2 v; } S;
"""
SETUP = """
float2 a[4]; float2 v = (float2)(5, 6); int i = 1; S s[2];
a[0] = (float2)(9, 9); a[1] = (float2)(1, 2); a[2] = (float2)(3, 4); a[3] = (float2)(9, 9);
s[0].v = (float2)(1, 2); s[1].v = (float2)(3, 4);
__private float2 *t = a + 1; __private S *u = s;
"""
VECTORS = " f[0] = a[1].x; f[1] = a[1].y; f[2] = a[2].x; f[3] = a[2].y;"
MEMBERS = " f[0] = s[0].v.x; f[1] = s[0].v.y; f[2] = s[1].v.x; f[3] = s[1].v.y;"
INDEX = " o[0] = i;"
POINTER = " o[0] = (int)(t - a);"
# The statements, and what they leave in ``f`` and ``o``.
KERNELS = {
    "pointer": ("*t++ += v;" + VECTORS + POINTER, [6, 8, 3, 4, 2]),
    "pointer_before": ("*++t -= v;" + VECTORS + POINTER, [1, 2, -2, -2, 2]),
    "offset": ("*(a + i++) *= v;" + VECTORS + INDEX, [5, 12, 3, 4, 2]),
    "index": ("a[i++] += v;" + VECTORS + INDEX, [6, 8, 3, 4, 2]),
    "pointer_and_index": (
        "*t++ += v; a[i++] *= 2.0f;" + VECTORS + INDEX,
        [12, 16, 3, 4, 2],
    ),
    "scalar": ("a[i++] *= 2.0f;" + VECTORS + INDEX, [2, 4, 3, 4, 2]),
    "call": ("a[next(&i)] /= a[1];" + VECTORS + INDEX, [1, 2, 3, 2, 2]),
    "value": (
        "float2 r = (*t++ += v); a[2] = r + r;" + VECTORS + POINTER,
        [6, 8, 12, 16, 2],
    ),
    "for_update": (
        "for (; i < 3; a[i++] += v) { }" + VECTORS + INDEX,
        [6, 8, 8, 10, 3],
    ),
    "member": ("(u++)->v += v;" + MEMBERS + " o[0] = (int)(u - s);", [6, 8, 3, 4, 1]),
    "value_moves": ("a[1] += a[++i];" + VECTORS + INDEX, [4, 6, 3, 4, 2]),
}


def translate(tmp_path, statements, backend):
    path = tmp_path / "kernel.cl"
    path.write_text(
        f"{HELPERS}__kernel void run({PARAMETERS}) {{ {SETUP} {statements} }}"
    )
    return crosstl.translate(str(path), backend=backend, format_output=False)


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("name", KERNELS)
def test_target_of_a_compound_assignment_moves_once(tmp_path, name, backend):
    statements, expected = KERNELS[name]
    assert run(tmp_path, translate(tmp_path, statements, backend)) == expected


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("target", ["a[i]", "*t", "u->v"])
def test_target_without_side_effects_is_named_twice(tmp_path, target, backend):
    code = translate(tmp_path, f"{target} += v;", backend)
    assert f"{target} = cgl_float2_add({target}, v);" in code


@pytest.mark.parametrize("backend", ["cuda", "hip"])
@pytest.mark.parametrize("operator", ["%=", "&=", "|=", "^=", "<<=", ">>="])
def test_integer_operators_name_a_moving_target_once(tmp_path, operator, backend):
    statements = f"int2 b[2]; int k = 0; b[k++] {operator} (int2)(3, 2);"
    assert translate(tmp_path, statements, backend).count("k++") == 1
