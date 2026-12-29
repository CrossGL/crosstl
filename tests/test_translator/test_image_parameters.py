"""GLSL output for functions that change the texels of an image they are given.

A GLSL image parameter has no format, which ``imageAtomicAdd`` needs, so a call with an image of the program calls a
copy of the function that names it.
"""

import crosstl
from tools.coverage import validators

LOCAL_FUNCTION = """#version 450
layout(local_size_x=1) in;
layout(r32ui, binding=0) uniform uimage2D t;
layout(std430, binding=1) buffer O { uint o[]; };
uint bump(layout(r32ui) uimage2D q, ivec2 p) { return imageAtomicMax(q, p, 7u); }
uint twice(layout(r32ui) uimage2D q, ivec2 p) { return bump(q, p) + bump(q, p + 1); }
void main() { o[0] = twice(t, ivec2(gl_GlobalInvocationID.xy)); }
"""

SHARED_NAMES = """
shader main {
    uint __raise(uimage2D t @r32ui, ivec2 p) { return imageAtomicMax(t, p, 7u); }
    int lower(iimage2D u @r32i, ivec2 p) { return imageAtomicMin(u, p, 7); }
    compute {
        @ stage_entry
        void main(uimage2D u @r32ui @binding(0), iimage2D t @r32i @binding(1), RWStructuredBuffer<int> o @binding(2),
                  uvec3 id @gl_GlobalInvocationID) {
            ivec2 p = ivec2(id.xy);
            o[0] = int(__raise(u, p)) + lower(t, p);
        }
    }
}
"""


def glsl(tmp_path, source, suffix):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), "opengl", format_output=False)
    if validators.available("glsl"):
        verdict = validators.validate("glsl", code, "compute")
        assert verdict.accepted, verdict.log
    return code


def test_functions_of_a_stage_change_the_image_they_are_given(tmp_path):
    code = glsl(tmp_path, LOCAL_FUNCTION, ".comp")
    assert "imageAtomicMax(t, p, 7u)" in code
    assert "imageAtomicMax(q," not in code


def test_a_parameter_may_have_the_name_of_another_image(tmp_path):
    code = glsl(tmp_path, SHARED_NAMES, ".cgl")
    assert "imageAtomicMax(u, p, 7u)" in code
    assert "imageAtomicMin(t, p, 7)" in code
