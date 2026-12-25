"""Functions of a GLSL tessellation stage that use the stage's inputs and outputs, in HLSL and Slang output.

HLSL hands the patch, the invocation and the domain location to the entry point as parameters and takes the outputs as
its return value. A function that used them was refused; it now takes what it uses as parameters.
"""

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_glsl_tessellation import (
    HlslTessellationStageError,
)

CONTROL = """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec3 normal[];
layout(location = 0) out vec3 outNormal[];
layout(location = 1) patch out vec4 tint;
layout(set = 0, binding = 0) uniform Params { float level; };
float edge(int i, int j) { return dot(gl_in[j].gl_Position.xyz - gl_in[i].gl_Position.xyz, normal[i]); }
float opposite() { return edge(1, 2) + float(gl_PrimitiveID); }
float scale(float x) { return x * level; }
void levels(float value) {
    gl_TessLevelOuter[0] = scale(value);
    gl_TessLevelOuter[1] = value;
    gl_TessLevelOuter[2] = value;
    gl_TessLevelInner[0] = value;
    tint = vec4(value);
}
vec3 pick(float normal) { vec3 outNormal = vec3(normal); return outNormal; }
void place() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    outNormal[gl_InvocationID] = pick(opposite());
}
void main() {
    place();
    if (gl_InvocationID == 0) { levels(opposite()); }
}
"""

EVALUATION = """#version 460
layout(LAYOUT) in;
layout(location = 0) in vec3 normal[];
layout(location = 0) out vec3 outNormal;
layout(location = 1) flat out int primitive;
vec2 blend(vec2 a, vec2 b) { return a * gl_TessCoord.x + b * gl_TessCoord.y; }
vec3 blend(vec3 a, vec3 b) { return a * gl_TessCoord.x + b * gl_TessCoord.z; }
void place(vec4 position) {
    gl_Position = position * gl_TessLevelOuter[0];
    primitive = gl_PrimitiveID;
    outNormal = blend(normal[0], normal[1]) + vec3(blend(normal[0].xy, normal[2].xy), 1.0);
}
void main() { place(gl_in[0].gl_Position); }
"""

TRIANGLES = EVALUATION.replace("LAYOUT", "triangles")
QUADS = EVALUATION.replace("LAYOUT", "quads")


def _translate(tmp_path, source, suffix, backend="directx"):
    path = tmp_path / f"shader.{suffix}"
    path.write_text(source)
    return crosstl.translate(str(path), backend=backend)


def test_functions_take_the_hull_values_they_use(tmp_path):
    code = re.sub(r"\s+", " ", _translate(tmp_path, CONTROL, "tesc"))
    assert "float edge(InputPatch<HullInput, 3> patch, int i, int j)" in code
    assert "dot((patch[j].position.xyz - patch[i].position.xyz), patch[i].normal)" in (
        code
    )
    # Used only by the function it calls, and passed on.
    assert "float opposite(InputPatch<HullInput, 3> patch, int primitiveID)" in code
    assert "edge(patch, 1, 2)" in code
    # A function that uses none of them keeps its parameters.
    assert "float scale(float x)" in code
    assert "void levels(inout HullPatchState patchState, float value)" in code
    assert (
        "void place(InputPatch<HullInput, 3> patch, int invocationID, int primitiveID, "
        "inout HullOutput controlPoint)"
    ) in code
    assert "controlPoint.outNormal = pick(opposite(patch, primitiveID))" in code


def test_functions_take_the_domain_values_they_use(tmp_path):
    code = re.sub(r"\s+", " ", _translate(tmp_path, QUADS, "tese").replace("\n", " "))
    # Overloads take the same values, whichever of them uses more.
    assert "float2 blend(float3 tessCoord, float2 a, float2 b)" in code
    assert "float3 blend(float3 tessCoord, float3 a, float3 b)" in code
    assert "inout DomainOutput output, float4 position)" in code


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not installed")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
@pytest.mark.parametrize(
    "source, suffix, profile, entry",
    [
        (CONTROL, "tesc", "hs_6_0", "HSMain"),
        (TRIANGLES, "tese", "ds_6_0", "DSMain"),
        (QUADS, "tese", "ds_6_0", "DSMain"),
    ],
    ids=["control", "triangles", "quads"],
)
def test_dxc_compiles_the_functions(tmp_path, source, suffix, profile, entry, spirv):
    path = tmp_path / "shader.hlsl"
    path.write_text(_translate(tmp_path, source, suffix))
    options = ["-spirv"] if spirv else []
    result = subprocess.run(
        ["dxc", "-T", profile, "-E", entry, *options, str(path)]
        + ["-Fo", str(tmp_path / "shader.bin")],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.skipif(shutil.which("slangc") is None, reason="slangc is not installed")
@pytest.mark.parametrize(
    "source, suffix, stage",
    [(CONTROL, "tesc", "hull"), (TRIANGLES, "tese", "domain")],
    ids=["control", "triangles"],
)
def test_slangc_compiles_the_functions(tmp_path, source, suffix, stage):
    code = _translate(tmp_path, source, suffix, "slang")
    entry = re.search(rf'\[shader\("{stage}"\)\]\s*(?:\[[^\n]*\]\s*)*\w+ (\w+)\(', code)
    path = tmp_path / "shader.slang"
    path.write_text(code)
    result = subprocess.run(
        ["slangc", str(path), "-target", "hlsl", "-entry", "main"] + ["-stage", stage],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_function_that_two_stages_share_is_refused(tmp_path):
    source = """
    shader Shared {
        vec4 lifted() { return gl_in[0].gl_Position + gl_in[1].gl_Position; }
        tessellation_control {
            layout(vertices = 3) out;
            void main() {
                gl_out[gl_InvocationID].gl_Position = lifted();
                gl_TessLevelOuter[0] = 1.0;
            }
        }
        tessellation_evaluation {
            layout(triangles) in;
            void main() { gl_Position = lifted(); }
        }
    }
    """
    with pytest.raises(HlslTessellationStageError, match="another stage calls it too"):
        _translate(tmp_path, source, "cgl")


def test_each_invocation_writes_its_own_level(tmp_path):
    source = """#version 460
    layout(vertices = 3) out;
    void main() {
        gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
        gl_TessLevelOuter[gl_InvocationID] = 4.0;
        gl_TessLevelInner[0] = 4.0;
    }
    """
    # Three invocations write three outer levels, which only a triangle has.
    code = _translate(tmp_path, source, "tesc")
    assert '[domain("tri")]' in code
    assert "patchState.tessLevelOuter[invocationID] = 4.0;" in code
