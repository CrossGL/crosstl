"""Fragment inputs whose types differ between GLSL and Slang."""

import pytest

import crosstl
from tools.coverage import validators

PROGRAMS = {
    "offset.frag": (
        """#version 450
layout(location = 0) in vec4 v;
layout(location = 0) out vec4 c;
void main() { c = interpolateAtOffset(v, vec2(0.25, -0.5)) + float(gl_SampleMaskIn[0]); }
"""
    ),
    "interlock.frag": (
        """#version 310 es
#extension GL_NV_fragment_shader_interlock : require
precision highp float;
layout(pixel_interlock_ordered) in;
layout(binding = 0, std430) buffer B { uint n[]; };
layout(location = 0) out vec4 c;
void main() {
    beginInvocationInterlockNV();
    n[0] += 1u;
    endInvocationInterlockNV();
    c = vec4(1.0);
}
"""
    ),
}
EXPECTED = {
    "offset.frag": "EvaluateAttributeSnapped(",
    "interlock.frag": "RasterizerOrdered",
}


@pytest.mark.parametrize("name", sorted(PROGRAMS))
def test_slang_takes_the_input(tmp_path, name):
    path = tmp_path / name
    path.write_text(PROGRAMS[name], encoding="utf-8")
    code = crosstl.translate(str(path), "slang")
    assert EXPECTED[name] in code
    if not validators.missing("slang"):
        result = validators.validate("slang", code, "fragment")
        assert result.accepted, result.log + code
