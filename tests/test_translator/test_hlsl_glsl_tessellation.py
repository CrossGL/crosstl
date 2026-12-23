"""HLSL output of GLSL-form tessellation stages as hull and domain shaders.

The GLSL, GLSL ES and SPIR-V importers write a tessellation stage as GLSL declares one: per-vertex arrays, ``patch``
variables, ``gl_TessLevelOuter``/``gl_TessLevelInner`` and a parameterless ``main``. HLSL output refused every one of
them (missing ``domain``/``patchconstantfunc`` attributes, ``barrier`` outside compute, unsized module-scope arrays).
``raise_glsl_tessellation_stages`` now rewrites them into a hull shader with a patch-constant function and a domain
shader that takes its patch, which DXC compiles; what that form cannot carry is refused with a typed diagnostic.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_glsl_tessellation import (
    HlslTessellationStageError,
)

QUAD_CONTROL = """#version 460
layout(vertices = 4) out;
layout(location = 0) in vec3 normal[];
layout(location = 1) in vec2 uv[];
layout(location = 0) out vec3 outNormal[];
layout(location = 1) out vec2 outUv[];
layout(location = 2) patch out vec4 patchColor;
layout(set = 0, binding = 0) uniform Params { float level; };
void main() {
    gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
    outNormal[gl_InvocationID] = normalize(normal[gl_InvocationID]);
    outUv[gl_InvocationID] = uv[gl_InvocationID] + vec2(float(gl_PrimitiveID));
    barrier();
    if (gl_InvocationID == 0) {
        gl_TessLevelOuter[0] = level;
        gl_TessLevelOuter[1] = level;
        gl_TessLevelOuter[2] = level;
        gl_TessLevelOuter[3] = level;
        gl_TessLevelInner[0] = level;
        gl_TessLevelInner[1] = level;
        patchColor = vec4(uv[0], uv[1]);
    }
}
"""

QUAD_EVALUATION = """#version 460
layout(quads, fractional_odd_spacing, cw) in;
layout(location = 0) in vec3 normal[];
layout(location = 2) patch in vec4 patchColor;
layout(location = 0) out vec3 outNormal;
layout(location = 1) flat out int primitive;
layout(location = 2) out vec4 color;
void main() {
    vec2 t = gl_TessCoord.xy;
    vec4 a = mix(gl_in[0].gl_Position, gl_in[1].gl_Position, t.x);
    vec4 b = mix(gl_in[3].gl_Position, gl_in[2].gl_Position, t.x);
    gl_Position = mix(a, b, t.y);
    outNormal = normal[0] * gl_TessLevelOuter[3] + normal[2] * gl_TessLevelInner[1];
    primitive = gl_PrimitiveID;
    color = patchColor;
    if (t.x > 0.5) { return; }
    color *= 2.0;
}
"""

# No layout on the stage: the triangle domain comes from the levels it writes.
TRIANGLE_CONTROL = """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    gl_TessLevelOuter[0] = 2.0;
    gl_TessLevelOuter[1] = 2.0;
    gl_TessLevelOuter[2] = 2.0;
    gl_TessLevelInner[0] = 3.0;
}
"""

ISOLINE_CONTROL = """#version 460
layout(vertices = 2) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    gl_TessLevelOuter[0] = 1.0;
    gl_TessLevelOuter[1] = 8.0;
}
"""

ISOLINE_EVALUATION = """#version 460
layout(isolines, equal_spacing) in;
layout(location = 0) in vec4 position[];
void main() {
    gl_Position = mix(position[0], position[1], gl_TessCoord.x) + vec4(gl_TessCoord.z);
}
"""

BOTH_STAGES = """shader Both {
    tessellation_control {
        layout(vertices = 3) out;
        vec4 position[32] @input @location(0);
        vec4 outPosition[3] @output @location(0);
        int gl_InvocationID @input @gl_InvocationID;
        float gl_TessLevelOuter[4] @output @gl_TessLevelOuter @patch;
        float gl_TessLevelInner[2] @output @gl_TessLevelInner @patch;
        void main() {
            outPosition[gl_InvocationID] = position[gl_InvocationID];
            barrier();
            if (gl_InvocationID == 0) {
                gl_TessLevelOuter[0] = 2.0;
                gl_TessLevelOuter[1] = 2.0;
                gl_TessLevelOuter[2] = 2.0;
                gl_TessLevelInner[0] = 3.0;
            }
        }
    }
    tessellation_evaluation {
        layout(triangles, fractional_odd_spacing, cw) in;
        vec4 outPosition[3] @input @location(0);
        vec3 gl_TessCoord @input @gl_TessCoord;
        vec4 gl_Position @output @gl_Position;
        int gl_PatchVerticesIn @input @gl_PatchVerticesIn;
        void main() {
            vec4 sum = vec4(0.0);
            for (int i = 0; i < gl_PatchVerticesIn; i++) {
                sum += outPosition[i] * gl_TessCoord[i];
            }
            gl_Position = sum;
        }
    }
}
"""

# The evaluation stage reads only gl_TessCoord: its domain shader still takes the hull's patch, whose size DXIL
# records as the domain's input control point count.
LOCATION_ONLY = BOTH_STAGES.replace(
    """        vec4 outPosition[3] @input @location(0);
        vec3 gl_TessCoord @input @gl_TessCoord;
        vec4 gl_Position @output @gl_Position;
        int gl_PatchVerticesIn @input @gl_PatchVerticesIn;
        void main() {
            vec4 sum = vec4(0.0);
            for (int i = 0; i < gl_PatchVerticesIn; i++) {
                sum += outPosition[i] * gl_TessCoord[i];
            }
            gl_Position = sum;
        }""",
    """        vec3 gl_TessCoord @input @gl_TessCoord;
        vec4 gl_Position @output @gl_Position;
        void main() {
            gl_Position = vec4(gl_TessCoord, 1.0);
        }""",
)

# Each control stage below breaks one rule the hull form needs, with the reason code it is refused with.
REFUSED_CONTROL = {
    "output-element": (
        """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    barrier();
    gl_TessLevelOuter[0] = outPosition[0].x;
    gl_TessLevelOuter[1] = 1.0;
    gl_TessLevelOuter[2] = 1.0;
    gl_TessLevelInner[0] = 1.0;
}
"""
    ),
    "patch-read": (
        """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
layout(location = 1) patch out float shared_level;
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    if (gl_InvocationID == 0) { shared_level = 4.0; }
    barrier();
    gl_TessLevelOuter[0] = shared_level;
    gl_TessLevelOuter[1] = shared_level;
    gl_TessLevelOuter[2] = shared_level;
    gl_TessLevelInner[0] = shared_level;
}
"""
    ),
    "memory-write": (
        """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
layout(std430, binding = 0) buffer Counts { uint counts[]; };
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    counts[gl_InvocationID] = 1u;
    gl_TessLevelOuter[0] = 1.0;
    gl_TessLevelOuter[1] = 1.0;
    gl_TessLevelOuter[2] = 1.0;
    gl_TessLevelInner[0] = 1.0;
}
"""
    ),
    "atomic": (
        """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
layout(std430, binding = 0) buffer Counts { uint total; };
void main() {
    outPosition[gl_InvocationID] = position[gl_InvocationID];
    atomicAdd(total, 1u);
    gl_TessLevelOuter[0] = 1.0;
    gl_TessLevelOuter[1] = 1.0;
    gl_TessLevelOuter[2] = 1.0;
    gl_TessLevelInner[0] = 1.0;
}
"""
    ),
}


def _translate(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def _attributes(code):
    return dict(re.findall(r"\[(\w+)\(\"?([\w]+)\"?\)\]", code))


def test_quad_control_stage_becomes_a_hull_shader(tmp_path):
    code = _translate(tmp_path, QUAD_CONTROL, ".tesc")

    attributes = _attributes(code)
    assert attributes["domain"] == "quad"
    assert attributes["partitioning"] == "integer"
    assert attributes["outputtopology"] == "triangle_ccw"
    assert attributes["outputcontrolpoints"] == "4"
    assert attributes["patchconstantfunc"] == "main_patch_constants"
    assert (
        "InputPatch<HullInput, 4> patch, uint invocationID : SV_OutputControlPointID"
        in code
    )
    assert "float tessLevelOuter[4] : SV_TessFactor;" in code
    assert "float tessLevelInner[2] : SV_InsideTessFactor;" in code
    assert re.search(r"float4 patchColor\s*:\s*TEXCOORD2;", code)
    # Every invocation runs once more in the patch-constant function, in order.
    assert "for (int invocation = 0; (invocation < 4); invocation++)" in code
    assert "barrier" not in code
    assert "GroupMemoryBarrierWithGroupSync" not in code
    assert "gl_" not in code


def test_quad_evaluation_stage_becomes_a_domain_shader(tmp_path):
    code = _translate(tmp_path, QUAD_EVALUATION, ".tese")

    attributes = _attributes(code)
    assert attributes == {"domain": "quad", "shader": "domain"}
    assert re.search(r"float2 \w+ : SV_DomainLocation", code)
    assert re.search(r"const OutputPatch<DomainInput, 4> \w+", code)
    assert "float tessLevelOuter[4] : SV_TessFactor;" in code
    assert "float tessLevelInner[2] : SV_InsideTessFactor;" in code
    assert re.search(r"nointerpolation int primitive\s*:\s*TEXCOORD1;", code)
    assert "gl_" not in code


def test_control_stage_domain_follows_the_levels_it_writes(tmp_path):
    triangle = _attributes(_translate(tmp_path, TRIANGLE_CONTROL, ".tesc"))
    isoline = _attributes(_translate(tmp_path, ISOLINE_CONTROL, ".tesc"))

    assert triangle["domain"] == "tri"
    assert triangle["outputcontrolpoints"] == "3"
    assert isoline["domain"] == "isoline"
    assert isoline["outputtopology"] == "line"


def test_isoline_evaluation_reads_a_two_component_location(tmp_path):
    code = _translate(tmp_path, ISOLINE_EVALUATION, ".tese")

    assert _attributes(code)["domain"] == "isoline"
    assert re.search(r"float2 \w+ : SV_DomainLocation", code)
    # GLSL defines gl_TessCoord.z as 0.0 for isolines.
    assert re.search(r"float3\(\w+, 0\.0\)", code)


def test_both_stages_link_the_domain_to_the_hull_outputs(tmp_path):
    code = _translate(tmp_path, BOTH_STAGES, ".cgl")

    attributes = _attributes(code)
    assert attributes["domain"] == "tri"
    # The hull names the evaluation stage's spacing and winding.
    assert attributes["partitioning"] == "fractional_odd"
    assert attributes["outputtopology"] == "triangle_cw"
    assert "HSMain" in code and "DSMain" in code
    assert "OutputPatch<HullOutput, 3>" in code
    # position[32] is gl_MaxPatchVertices, the draw's patch size, so the input patch is the output's.
    assert "InputPatch<HullInput, 3>" in code


def test_linked_evaluation_stage_takes_the_hull_patch_it_does_not_read(tmp_path):
    assert LOCATION_ONLY != BOTH_STAGES
    code = _translate(tmp_path, LOCATION_ONLY, ".cgl")

    assert re.search(r"const OutputPatch<HullOutput, 3> \w+", code)
    assert "gl_" not in code


@pytest.mark.parametrize("reason", sorted(REFUSED_CONTROL))
def test_control_stages_the_hull_form_cannot_carry_are_refused(tmp_path, reason):
    with pytest.raises(HlslTessellationStageError) as raised:
        _translate(tmp_path, REFUSED_CONTROL[reason], ".tesc")
    expected = "memory-write" if reason == "atomic" else reason
    assert raised.value.reason_code == expected
    assert "directx-glsl-tessellation-unsupported" in str(raised.value.code)


def test_evaluation_stage_without_a_patch_size_is_refused(tmp_path):
    source = """#version 460
layout(triangles) in;
layout(location = 0) in vec4 position[];
void main() {
    vec4 sum = vec4(0.0);
    for (int i = 0; i < gl_PatchVerticesIn; i++) { sum += position[i]; }
    gl_Position = sum;
}
"""
    with pytest.raises(HlslTessellationStageError) as raised:
        _translate(tmp_path, source, ".tese")
    assert raised.value.reason_code == "patch-size"


def test_evaluation_stage_that_reads_no_control_point_is_refused_without_its_hull(
    tmp_path,
):
    # HLSL needs the hull's patch size and control-point structure for the domain's OutputPatch; GLSL takes the
    # patch the draw supplies, so neither is known without the control stage.
    source = """#version 460
layout(triangles) in;
void main() { gl_Position = vec4(gl_TessCoord, 1.0); }
"""
    with pytest.raises(HlslTessellationStageError) as raised:
        _translate(tmp_path, source, ".tese")
    assert raised.value.reason_code == "patch-size"


def _dxc(tmp_path, code, profile, entry, spirv):
    shader = tmp_path / f"{entry}.hlsl"
    shader.write_text(code, encoding="utf-8")
    command = [shutil.which("dxc"), "-T", profile, "-E", entry, "-HV", "2021"]
    command += ["-spirv", "-fspv-target-env=vulkan1.1"] if spirv else []
    command += [shader.name, "-Fo", f"{entry}.out"]
    result = subprocess.run(
        command, capture_output=True, text=True, cwd=tmp_path, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr


DXC_CASES = [
    ("quad-control", QUAD_CONTROL, ".tesc", (("hs_6_6", "HSMain"),)),
    ("quad-evaluation", QUAD_EVALUATION, ".tese", (("ds_6_6", "DSMain"),)),
    ("triangle-control", TRIANGLE_CONTROL, ".tesc", (("hs_6_6", "HSMain"),)),
    ("isoline-control", ISOLINE_CONTROL, ".tesc", (("hs_6_6", "HSMain"),)),
    ("isoline-evaluation", ISOLINE_EVALUATION, ".tese", (("ds_6_6", "DSMain"),)),
    ("both", BOTH_STAGES, ".cgl", (("hs_6_6", "HSMain"), ("ds_6_6", "DSMain"))),
    (
        "location-only",
        LOCATION_ONLY,
        ".cgl",
        (("hs_6_6", "HSMain"), ("ds_6_6", "DSMain")),
    ),
]


@pytest.mark.skipif(shutil.which("dxc") is None, reason="dxc is not available")
@pytest.mark.parametrize("spirv", [False, True], ids=["dxil", "spirv"])
@pytest.mark.parametrize(
    "source, suffix, entries",
    [case[1:] for case in DXC_CASES],
    ids=[case[0] for case in DXC_CASES],
)
def test_dxc_compiles_the_hull_and_domain_shaders(
    tmp_path, source, suffix, entries, spirv
):
    code = _translate(tmp_path, source, suffix)
    for profile, entry in entries:
        _dxc(tmp_path, code, profile, entry, spirv)


@pytest.mark.skipif(
    shutil.which("dxc") is None
    or shutil.which("glslangValidator") is None
    or shutil.which("spirv-dis") is None,
    reason="dxc, glslangValidator or spirv-dis is not available",
)
@pytest.mark.parametrize(
    "source, stage, profile, entry",
    [
        (QUAD_CONTROL, "tesc", "hs_6_6", "HSMain"),
        (QUAD_EVALUATION, "tese", "ds_6_6", "DSMain"),
    ],
    ids=["control", "evaluation"],
)
def test_spirv_tessellation_stages_compile_as_hlsl(
    tmp_path, source, stage, profile, entry
):
    glsl = tmp_path / f"shader.{stage}"
    glsl.write_text(source, encoding="utf-8")
    for command in (
        ["glslangValidator", "-V", glsl.name, "-o", "shader.spv"],
        ["spirv-dis", "shader.spv", "-o", "shader.spvasm"],
    ):
        result = subprocess.run(command, capture_output=True, text=True, cwd=tmp_path)
        assert result.returncode == 0, result.stdout + result.stderr
    code = crosstl.translate(
        str(tmp_path / "shader.spvasm"), backend="directx", format_output=False
    )
    # The importer keeps glslang's unused gl_PerVertex block type; no stage built-in is read by name.
    assert not re.search(r"gl_(in|out|TessLevel|TessCoord|InvocationID)\b", code)
    _dxc(tmp_path, code, profile, entry, spirv=False)
