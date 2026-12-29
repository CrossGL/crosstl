"""Global variables that start from a built-in input, and a fragment position that a stage takes twice.

GLSL lets ``float side = gl_FrontFacing ? 1.0 : -1.0;`` stand outside a function. The other languages have no such
value there: Metal and WGSL output named an identifier that nothing declares, and a program with two stages computed
the value in the stage that has no such input as well.
"""

import re

import pytest

import crosstl
from tests.kernel_value_helpers import VALUE_TARGETS, kernel_values
from tools.coverage import validators

LANGUAGES = {
    "directx": "hlsl",
    "opengl": "glsl",
    "vulkan": "spirv",
    "wgsl": "wgsl",
    "slang": "slang",
    "metal": "metal",
}

STAGES = """shader Stages {
    STATICfloat half_index = float(gl_VertexID) * 0.5;
    STATICfloat side = gl_FrontFacing ? 1.0 : -1.0;
    float start() { return gl_FragCoord.x * side; }
    STATICfloat edge = start() + 1.0;
    float shade_of(float x) { return x * edge; }
    struct VSOutput { vec4 place @ gl_Position; float shade; };
    vertex { VSOutput main(vec3 p @ POSITION) {
        VSOutput o; o.place = vec4(p, 1.0); o.shade = half_index; return o;
    } }
    fragment { vec4 main(VSOutput i) @ gl_FragColor { return vec4(shade_of(i.shade)); } }
}
"""

KERNEL = """shader Kernel {
    static uint lane = gl_LocalInvocationIndex * 10u;
    static uint next = lane + 1u;
    uint start() { return gl_GlobalInvocationID.x + 100u; }
    static uint first = start();
    static uint unused = gl_WorkGroupID.x;
    RWStructuredBuffer<uint> data @binding(0);
    uint total() { lane += 1u; return lane + next + first; }
    compute {
        layout(local_size_x = 2, local_size_y = 1, local_size_z = 1) in;
        void main() { data[gl_GlobalInvocationID.x] = total() * 1000u + lane; }
    }
}
"""

POSITION = """shader Stages {
    struct VSOutput { vec4 place @ gl_Position; float shade; };
    float row() { return gl_FragCoord.y; }
    vertex { VSOutput main(vec3 p @ POSITION) {
        VSOutput o; o.place = vec4(p, 1.0); o.shade = p.x; return o;
    } }
    fragment { vec4 main(VSOutput i) @ gl_FragColor {
        i.place.x = 3.0;
        return vec4(gl_FragCoord.x * i.shade + row() + i.place.x);
    } }
}
"""


def _translated(tmp_path, source, target, suffix=".cgl"):
    path = tmp_path / f"program{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend=target, format_output=False)


def _check(target, code, stage):
    if validators.available(LANGUAGES[target]):
        verdict = validators.validate(LANGUAGES[target], code, stage)
        assert verdict.accepted, verdict.log


@pytest.mark.parametrize("qualifier", ["static ", ""], ids=["static", "plain"])
@pytest.mark.parametrize("target", LANGUAGES)
def test_each_stage_computes_the_values_it_uses(tmp_path, target, qualifier):
    code = _translated(tmp_path, STAGES.replace("STATIC", qualifier), target)
    if target == "metal":
        vertex, fragment = code.split("// Fragment Shader")
        assert "half_index = float(" in vertex and "side = " not in vertex
        assert "half_index" not in fragment
        assert fragment.index("side = ") < fragment.index("edge = start(")
    for stage in ("vertex", "fragment"):
        _check(target, code, stage)


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_glsl_global_reads_the_input_of_its_stage(tmp_path, target):
    source = """#version 450
float side = gl_FrontFacing ? 1.0 : -1.0;
layout(location = 0) in float shade;
layout(location = 0) out vec4 color;
float shade_of(float x) { return x * side; }
void main() { color = vec4(shade_of(shade)); }
"""
    code = _translated(tmp_path, source, target, ".frag")
    if target == "metal":
        assert re.search(r"bool (\w+) \[\[front_facing\]\]", code)
        assert not re.search(r"\bgl_FrontFacing", code)
    _check(target, code, "fragment")


@pytest.mark.parametrize("target", VALUE_TARGETS)
def test_values_of_a_kernel(tmp_path, target):
    buffers = [("I", [0] * 4)]
    (values,) = kernel_values(tmp_path, KERNEL, target, buffers, 2, suffix=".cgl")
    # lane + 1, next and first of invocation i with the local index i % 2.
    expected = [
        (10 * (i % 2) + 1 + 10 * (i % 2) + 1 + i + 100) * 1000 + 10 * (i % 2) + 1
        for i in range(4)
    ]
    assert list(values) == expected


@pytest.mark.parametrize("target", LANGUAGES)
def test_a_fragment_stage_takes_its_position_once(tmp_path, target):
    code = _translated(tmp_path, POSITION, target)
    if target in {"metal", "wgsl"}:
        assert len(re.findall(r"\(position\)|\[\[position\]\]", code)) == 1
        # The stage writes to its input after the position is copied.
        copy = re.search(r"cgl_FragCoord(?:: vec4<f32>)? = i\.place;", code)
        assert copy.start() < code.index("i.place.x = 3.0")
    _check(target, code, "fragment")
