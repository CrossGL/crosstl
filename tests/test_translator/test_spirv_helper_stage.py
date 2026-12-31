"""Module helpers use the vertex count of the stage calling them."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.spirv_refusals import SpirvLoweringRefused
from tests.test_translator.test_tessellation_patches import _spirv_val


def _assembly(tmp_path, source):
    path = tmp_path / "shared.cgl"
    path.write_text(source)
    assembly = crosstl.translate(str(path), backend="vulkan", format_output=False)
    _spirv_val(tmp_path, assembly)
    return assembly


def _position_count(assembly, storage):
    definitions = dict(re.findall(r"^(%\d+) = (.*)$", assembly, re.MULTILINE))
    for position in re.findall(r"OpDecorate (%\d+) BuiltIn Position", assembly):
        op, pointer, direction = definitions[position].split()
        if op == "OpVariable" and direction == storage:
            array = definitions[pointer].split()[-1]
            assert definitions[array].startswith("OpTypeArray ")
            length = definitions[array].split()[-1]
            return int(definitions[length].split()[-1])
    pytest.fail(f"missing {storage} position")


_READ_INPUT = "vec4 read_position(int i) { return gl_in[i].gl_Position; }"
_GEOMETRY = """
    geometry {
        layout(PRIMITIVE) in;
        layout(points, max_vertices = 1) out;
        void main() {
            gl_Position = read_position(0);
            EmitVertex();
            EndPrimitive();
        }
    }
"""
_READ_OUTPUT = "vec4 read_position(int i) { return gl_out[i].gl_Position; }"
_CONTROL = """
    tessellation_control {
        layout(vertices = 3) out;
        void main() {
            gl_out[gl_InvocationID].gl_Position = gl_in[gl_InvocationID].gl_Position;
            gl_out[gl_InvocationID].gl_Position = read_position(gl_InvocationID) * 2.0;
        }
    }
"""


@pytest.mark.parametrize(
    "primitive, count",
    [
        ("points", 1),
        ("lines", 2),
        ("triangles", 3),
        ("lines_adjacency", 4),
        ("triangles_adjacency", 6),
    ],
)
def test_a_module_helper_uses_the_geometry_input_primitive(tmp_path, primitive, count):
    source = (
        "shader S {" + _READ_INPUT + _GEOMETRY.replace("PRIMITIVE", primitive) + "}"
    )
    assert _position_count(_assembly(tmp_path, source), "Input") == count


def test_a_module_helper_uses_the_output_patch_size(tmp_path):
    source = "shader S {" + _READ_OUTPUT + _CONTROL + "}"
    assert _position_count(_assembly(tmp_path, source), "Output") == 3


def test_an_unrelated_stage_does_not_supply_the_size(tmp_path):
    vertex = "vertex { void main() { gl_Position = vec4(1.0); } }"
    geometry = _GEOMETRY.replace("PRIMITIVE", "lines")
    assembly = _assembly(tmp_path, "shader S {" + _READ_INPUT + vertex + geometry + "}")
    assert "OpEntryPoint Vertex" in assembly and "OpEntryPoint Geometry" in assembly
    assert _position_count(assembly, "Input") == 2


@pytest.mark.parametrize(
    "helper, first, other, message",
    [
        (
            _READ_INPUT,
            _GEOMETRY.replace("PRIMITIVE", "lines"),
            _GEOMETRY.replace("PRIMITIVE", "triangles"),
            "input primitive",
        ),
        (
            _READ_OUTPUT,
            _CONTROL,
            _CONTROL.replace("vertices = 3", "vertices = 5"),
            "patch size",
        ),
    ],
    ids=["multiple-geometries", "multiple-patches"],
)
def test_a_shared_helper_does_not_pick_one_of_two_sizes(
    tmp_path, helper, first, other, message
):
    with pytest.raises(SpirvLoweringRefused, match=message):
        _assembly(tmp_path, "shader S {" + helper + first + other + "}")
