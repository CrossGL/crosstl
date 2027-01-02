"""Clip and cull declarations are needed only when emitting a graphics stage."""

import pytest

from crosstl.translator import ast as A
from crosstl.translator import parse
from crosstl.translator.codegen.GLSL_codegen import GLSLCodeGen
from crosstl.translator.codegen.glsl_per_vertex_inputs import sized_per_vertex_inputs


def _stage(name, entry="run"):
    return f"{name} {{ @stage_entry void {entry}() {{}} }}"


@pytest.mark.parametrize(
    "stages, selected",
    [
        (_stage("compute"), None),
        (_stage("compute"), "compute"),
        (_stage("compute") + _stage("fragment", "shade"), "cs"),
        (_stage("compute") + _stage("compute", "second"), None),
    ],
)
def test_compute_kernels_need_no_vertex_distance_walk(monkeypatch, stages, selected):
    program = parse("shader S {" + stages + "}")
    generator = GLSLCodeGen()
    generator.current_target_stage = selected

    def unexpected(_):
        pytest.fail("scanned a compute kernel for per-vertex distances")

    monkeypatch.setattr(A.ASTNode, "walk", unexpected)
    assert sized_per_vertex_inputs(generator, program) == ""


def test_selected_graphics_stage_keeps_its_distance_array():
    program = parse("shader S {" + _stage("compute") + """
        fragment {
            float gl_ClipDistance[3];
            @stage_entry void shade() {
                int i = 1;
                float value = gl_ClipDistance[i];
            }
        }
        }""")
    generator = GLSLCodeGen()
    generator.current_target_stage = A.ShaderStage.FRAGMENT
    assert (
        sized_per_vertex_inputs(generator, program) == "in float gl_ClipDistance[3];\n"
    )
