"""Indexes with side effects, names that hide a buffer, and matrix columns chosen while the program runs."""

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer A { int a[]; };
layout(std430, binding = 1) buffer O { float o[]; };
void main() {
    int i = a[0];
    int k = i;
    float t[4] = float[4](1, 2, 3, 4);
    o[0] = t[k-- - 3];
    o[1] = t[k++ - 3] + t[-(-k) - 2] * 10;
    o[2] = k;
    mat2x3 q = mat2x3(1, 2, 3, 4, 5, 6);
    q[i - 4] = vec3(i);
    o[3] = q[0].x * 100 + q[1].z;
    q[i - 4].y += 2;
    o[4] = q[1].y;
    o[5] = float(fma(i, 2, 1));
}
"""
VALUES = [3, 2 + 40, 5, 105, 7, 11]

SHADOWS = """shader T {
struct P { float x; float y; };
float pick(vec2 a) { return a.y * 10 + a.x; }
float member(P a) { return a.y; }
compute {
    buffer vec2* a;
    buffer float* o;
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    void main() {
        P p;
        p.x = 1;
        p.y = 2;
        o[0] = pick(a[1]);
        o[1] = member(p);
        {
            vec2 a = vec2(3, 4);
            o[2] = a.y;
        }
        o[3] = a[0].x;
    }
}
}
"""

STEPS = """shader T {
compute {
    buffer int* a;
    buffer float* o;
    layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
    void main() {
        int k = a[0];
        float t[4] = {1, 2, 3, 4};
        o[0] = t[k-- - 3];
        o[1] = k;
    }
}
}
"""


def _run(tmp_path, source, suffix, target, buffers):
    if not validators.available(VALUE_TARGETS[target] or "spirv"):
        pytest.skip(f"no validator for {target}")
    return kernel_values(tmp_path, source, target, buffers, 1, suffix=suffix)


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_an_index_steps_its_variable_after_the_read(tmp_path, target):
    buffers = [("i", [5]), ("f", [0.0] * 6)]
    assert _run(tmp_path, GLSL, ".comp", target, buffers)[1] == pytest.approx(VALUES)


@pytest.mark.parametrize("target", sorted(VALUE_TARGETS))
def test_a_parameter_hides_a_buffer_of_the_same_name(tmp_path, target):
    buffers = [("f", [5, 6, 7, 8]), ("f", [0.0] * 4)]
    found = _run(tmp_path, SHADOWS, ".cgl", target, buffers)[1]
    assert found == pytest.approx([87, 2, 4, 5])


def test_slang_keeps_a_postfix_step_inside_an_index(tmp_path):
    found = _run(tmp_path, STEPS, ".cgl", "slang", [("i", [5]), ("f", [0.0] * 2)])
    assert found[1] == pytest.approx([3, 4])
    path = tmp_path / "steps.cgl"
    path.write_text(STEPS)
    code = crosstl.translate(str(path), "slang", format_output=False)
    assert "k--" in code
    assert "--k" not in code
