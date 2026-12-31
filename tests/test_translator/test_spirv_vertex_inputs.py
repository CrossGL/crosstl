"""The SPIR-V vertex prepass keeps declarations and avoids unrelated walks."""

import pytest

from crosstl.translator import parse
from crosstl.translator.codegen import spirv_module_assembly as assembly
from crosstl.translator.codegen import spirv_per_vertex_builtins as per_vertex
from crosstl.translator.codegen.SPIRV_codegen import VulkanSPIRVCodeGen
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from tests.test_translator.test_tessellation_patches import _spirv_val


def test_distances_survive_without_a_vertex_block_or_stream(tmp_path, monkeypatch):
    def unexpected(*args):
        pytest.fail("traversed an absent interface")

    monkeypatch.setattr(assembly, "geometry_output_streams", unexpected)
    monkeypatch.setattr(per_vertex._PerVertexLowering, "visit", unexpected)
    generator = VulkanSPIRVCodeGen()
    program = parse("""
        shader S {
            out float gl_ClipDistance[4];
            vertex {
                void main() {
                    gl_Position = vec4(1.0);
                    gl_ClipDistance[2] = 0.5;
                }
            }
        }
    """)
    code = generator.generate(program)
    assert generator.per_vertex_distance_sizes == {"gl_ClipDistance": 4}
    assert code.count("BuiltIn ClipDistance") == 1
    _spirv_val(tmp_path, code)


def test_streams_and_block_reads_are_local_to_one_render(tmp_path):
    generator = VulkanSPIRVCodeGen()
    code = generator.generate(parse("""
        shader S {
            out vec4 extra @location(0) @StrEAm(1);
            geometry {
                layout(points) in;
                layout(points, max_vertices = 2) out;
                void main() {
                    gl_Position = gl_in[0].gl_Position;
                    EmitStreamVertex(0);
                    EndStreamPrimitive(0);
                    extra = gl_in[0].gl_Position * 2.0;
                    EmitStreamVertex(1);
                    EndStreamPrimitive(1);
                }
            }
        }
    """))
    assert generator.geometry_output_streams == {"extra": 1}
    assert " Stream 1" in code and "gl_PerVertexIn_gl_Position" in code
    _spirv_val(tmp_path, code)
    code = generator.generate(parse("shader S { compute { void main() {} } }"))
    assert generator.geometry_output_streams == {}
    assert " Stream " not in code
    _spirv_val(tmp_path, code)


@pytest.mark.parametrize(
    "stage, reason",
    [
        (
            "geometry { layout(points, max_vertices=1) out; void main() { EmitVertex(); } }",
            "input primitive",
        ),
        ("tessellation_control { void main() {} }", "output patch size"),
    ],
)
def test_empty_stages_still_check_their_layouts(stage, reason):
    generator = VulkanSPIRVCodeGen()
    program = parse("shader S {" + stage + "}")
    with pytest.raises(SpirvLoweringRefused, match=reason):
        per_vertex.lower_per_vertex_builtin_arrays(program, generator)
        generator.refusals.raise_pending()
