"""Metal refuses the stages it cannot write as entry points, with a typed diagnostic.

A tessellation control stage is neither HLSL's nor GLSL's if it takes parameters and names no patch-constant function. It
must not come out as a plain function that no Metal pipeline can call. A domain stage becomes a ``[[patch]]``
post-tessellation vertex function (``test_metal_post_tessellation.py`` and ``test_metal_glsl_tessellation.py``), a hull
or control stage a compute kernel (``test_metal_tessellation_control.py`` and
``test_metal_glsl_tessellation_control.py``) and a geometry stage a mesh function
(``test_metal_geometry_stages.py``).
"""

import pytest

from crosstl.translator.codegen.metal_codegen import MetalCodeGen
from crosstl.translator.codegen.metal_stage_refusals import MetalStageUnsupportedError
from crosstl.translator.diagnostics import TranslationDiagnostic
from crosstl.translator.lexer import Lexer
from crosstl.translator.parser import Parser

CODE = "project.translate.metal-stage-unsupported"

GEOMETRY = """
shader GeometryExpansion {
    struct VOut {
        vec4 position @ gl_Position;
        vec3 color @ COLOR;
    };

    vertex {
        VOut main() {
            VOut o;
            o.position = vec4(0.0, 0.0, 0.0, 1.0);
            o.color = vec3(1.0);
            return o;
        }
    }

    geometry {
        void main(triangle VOut input[3], inout TriangleStream<VOut> stream)
            @maxvertexcount(3) {
            stream.Append(input[0]);
            stream.RestartStrip();
        }
    }

    fragment {
        vec4 main(VOut input) @ gl_FragColor {
            return vec4(input.color, 1.0);
        }
    }
}
"""

TESSELLATION_CONTROL = """
shader TessControl {
    in vec4 inPosition @location(0)[];
    out vec4 outPosition @location(0)[];

    tessellation_control {
        layout(vertices = 3) out;

        void main(uint point @gl_InvocationID) {
            outPosition[point] = inPosition[point] * 2.0;
            barrier();
            gl_TessLevelOuter[0] = 1.0;
            gl_TessLevelInner[0] = 1.0;
        }
    }
}
"""


def parse(code):
    return Parser(Lexer(code).get_tokens()).parse()


def geometry_function_without_a_stage():
    """A program whose geometry entry is a function with the stage's qualifier, as programs built by hand have it."""
    ast = parse(GEOMETRY)
    (stage,) = (stage for key, stage in ast.stages.items() if key.value == "geometry")
    stage.entry_point.qualifiers = ["geometry"]
    ast.functions = [*(ast.functions or []), stage.entry_point]
    ast.stages = {key: other for key, other in ast.stages.items() if other is not stage}
    return ast


@pytest.mark.parametrize(
    ("program", "stage", "phrase"),
    [
        (
            geometry_function_without_a_stage,
            "geometry",
            "Metal has no geometry stage",
        ),
        (
            lambda: parse(TESSELLATION_CONTROL),
            "tessellation_control",
            "compute kernel",
        ),
    ],
)
def test_metal_refuses_stage_without_metal_entry_point(program, stage, phrase):
    with pytest.raises(MetalStageUnsupportedError) as raised:
        MetalCodeGen().generate(program())
    error = raised.value
    assert isinstance(error, TranslationDiagnostic)
    assert error.code == CODE
    assert error.project_diagnostic_code == CODE
    assert error.stage == stage
    assert error.target == "metal"
    assert phrase in str(error)

    with pytest.raises(MetalStageUnsupportedError):
        MetalCodeGen().generate_stage(program(), stage)


def test_metal_emits_the_other_stages_of_a_program_with_a_geometry_stage():
    ast = parse(GEOMETRY)
    vertex = MetalCodeGen().generate_stage(ast, "vertex")
    fragment = MetalCodeGen().generate_stage(parse(GEOMETRY), "fragment")

    assert "vertex VOut vertex_main" in vertex
    assert "fragment float4 fragment_main" in fragment
    for code in (vertex, fragment):
        assert "Stream" not in code
        assert "geometry_main" not in code
