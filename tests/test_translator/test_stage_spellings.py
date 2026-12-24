"""Both CrossGL spellings of the geometry and tessellation stages, on every backend that has the stages.

The GLSL importer writes ``layout`` qualifiers, ``gl_in`` and ``EmitVertex``; the HLSL importer writes attributes,
patches and streams. Each of them has to give a stage that the target's own compiler accepts.
"""

import pytest

import crosstl
from tools.coverage import validators

LANGUAGES = {
    "opengl": "glsl",
    "directx": "hlsl",
    "vulkan": "spirv",
    "slang": "slang",
}

HLSL_PATCH = """
struct Corner { float4 position : SV_Position; float3 color : COLOR; };
struct Factors { float edges[3] : SV_TessFactor; float inside : SV_InsideTessFactor; };
Factors factors(InputPatch<Corner, 3> patch) {
    Factors f;
    f.edges[0] = f.edges[1] = f.edges[2] = 2.0;
    f.inside = 2.0;
    return f;
}
[domain("tri")] [partitioning("integer")] [outputtopology("triangle_cw")] [outputcontrolpoints(3)]
[patchconstantfunc("factors")]
Corner HSMain(InputPatch<Corner, 3> patch, uint id : SV_OutputControlPointID) { return patch[id]; }
"""

# (stage, source language, source)
PROGRAMS = {
    "control with layouts": (
        "tessellation-control",
        "cgl",
        """shader Control {
    tessellation_control {
        layout(vertices = 3) out;
        layout(location = 0) out vec3 color[];
        void main() {
            gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
            color[gl_InvocationID] = gl_in[gl_InvocationID].gl_Position.xyz;
            if (gl_InvocationID == 0) {
                gl_TessLevelOuter[0] = 1.0;
                gl_TessLevelOuter[1] = 2.0;
                gl_TessLevelOuter[2] = 3.0;
                gl_TessLevelInner[0] = 4.0;
            }
        }
    }
}""",
    ),
    "control with attributes": ("tessellation-control", "hlsl", HLSL_PATCH),
    "evaluation with layouts": (
        "tessellation-evaluation",
        "cgl",
        """shader Evaluation {
    tessellation_evaluation {
        layout(triangles, equal_spacing, ccw) in;
        void main() {
            gl_Position = gl_TessCoord.x * gl_in[0].gl_Position + gl_TessCoord.y * gl_in[1].gl_Position
                + gl_TessCoord.z * gl_in[2].gl_Position;
        }
    }
}""",
    ),
    "geometry with layouts": (
        "geometry",
        "cgl",
        """shader Geometry {
    geometry {
        layout(triangles) in;
        layout(triangle_strip, max_vertices = 3) out;
        layout(location = 0) in vec2 uv[];
        layout(location = 0) out vec2 scaled;
        void main() {
            for (int i = 0; i < 3; i++) {
                gl_Position = gl_in[i].gl_Position;
                scaled = uv[i] * 2.0;
                EmitVertex();
            }
            EndPrimitive();
        }
    }
}""",
    ),
    "geometry with streams": (
        "geometry",
        "hlsl",
        """struct Corner { float4 position : SV_Position; float3 color : COLOR; };
[maxvertexcount(3)]
void GSMain(triangle Corner corners[3], inout TriangleStream<Corner> stream) {
    for (int i = 0; i < 3; i++) {
        Corner corner = corners[i];
        corner.position.x += 0.5;
        stream.Append(corner);
    }
    stream.RestartStrip();
}
""",
    ),
}


@pytest.mark.parametrize("backend", LANGUAGES)
@pytest.mark.parametrize("name", PROGRAMS)
def test_the_compiler_accepts_the_stage(tmp_path, name, backend):
    stage, extension, source = PROGRAMS[name]
    path = tmp_path / f"stage.{extension}"
    path.write_text(source, encoding="utf-8")
    code = crosstl.translate(str(path), backend=backend, format_output=False)
    language = LANGUAGES[backend]
    if not validators.available(language):
        pytest.skip(f"no {language} compiler is installed")
    verdict = validators.validate(language, code, stage)
    assert verdict.accepted, f"{verdict.log}\n{code}"
