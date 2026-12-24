"""GLSL extension functions and statements that CrossGL has under another name."""

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {"opengl": "glsl", "directx": "hlsl", "vulkan": "spirv"}
FRAGMENT = """#version 460
#extension GL_EXT_demote_to_helper_invocation : require
#extension GL_EXT_terminate_invocation : require
layout(location = 0) in vec2 uv;
layout(location = 0) out vec4 colour;
void main() {
    if (uv.x < 0.0) STATEMENT;
    colour = vec4(helperInvocationEXT() ? 1.0 : 0.0);
}
"""
BALLOT = """#version 460
#extension GL_ARB_shader_ballot : require
#extension GL_ARB_gpu_shader_int64 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Words { uint a[]; };
void main() {
    uint64_t ballot = ballotARB(a[3] > 0u);
    a[0] = readFirstInvocationARB(a[1]) + readInvocationARB(a[2], 1u) + uint(ballot);
    a[1] = gl_SubGroupSizeARB + gl_SubGroupInvocationARB + uint(gl_SubGroupLtMaskARB);
}
"""
FLOATS = """#version 460
#extension GL_EXT_shader_atomic_float : require
#extension GL_EXT_shader_atomic_float2 : require
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer Values { float a[]; } values;
layout(std430, binding = 1) buffer Others { float b[]; } others;
void main() { others.b[0] = CALL; }
"""


def translate(tmp_path, source, target, suffix, stage):
    path = tmp_path / f"program.{suffix}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=target, format_output=False)
    language = LANGUAGES.get(target, target)
    if validators.available(language):
        verdict = validators.validate(language, code, stage)
        assert verdict.accepted, verdict.log
    return code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang"])
@pytest.mark.parametrize("statement", ["demote", "terminateInvocation"])
def test_dropped_fragments(tmp_path, statement, target):
    source = FRAGMENT.replace("STATEMENT", statement)
    code = translate(tmp_path, source, target, "frag", "fragment")
    assert ("OpKill" if target == "vulkan" else "discard;") in code
    if target == "opengl":
        assert "gl_HelperInvocation" in code


@pytest.mark.parametrize("target", ["opengl", "directx", "vulkan", "slang"])
def test_arb_ballots(tmp_path, target):
    code = translate(tmp_path, BALLOT, target, "comp", "compute")
    if target == "opengl":
        assert "subgroupBroadcastFirst(" in code and "gl_SubgroupLtMask.xy" in code


@pytest.mark.parametrize(
    "target,call",
    [
        ("opengl", "atomicAdd(values.a[1], 1.0)"),
        ("opengl", "atomicMin(values.a[1], 1.0)"),
        ("opengl", "atomicMax(values.a[1], 1.0)"),
        ("opengl", "atomicExchange(values.a[1], 1.0)"),
        ("directx", "atomicAdd(values.a[1], 1.0)"),
        ("directx", "atomicExchange(values.a[1], 1.0)"),
    ],
)
def test_float_atomics_of_storage_blocks(tmp_path, target, call):
    source = FLOATS.replace("CALL", call)
    code = translate(tmp_path, source, target, "comp", "compute")
    if target == "opengl":
        assert "buffer valuesBuffer { uint values[]; };" in code
        # A block without a float atomic keeps its declaration.
        assert "float b[];" in code
        assert ("atomicExchange" if "Exchange" in call else "atomicCompSwap") in code
