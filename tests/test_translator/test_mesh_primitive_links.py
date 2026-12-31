"""Native mesh linkage changes only the matching fragment input frequency."""

import pytest

from tests.mesh_primitive_links import primitive_link

_TYPES = """
OpCapability Shader
OpMemoryModel Logical GLSL450
%1 = OpTypeFloat 32
%2 = OpTypeVector %1 3
%3 = OpTypeInt 32 0
%4 = OpConstant %3 1
%5 = OpConstant %3 2
%6 = OpTypeArray %2 %5
"""
_MESH = _TYPES + """
OpDecorate %10 Location 0
OpDecorate %11 Location 4
OpDecorate %11 PerPrimitiveEXT
OpDecorate %12 Location 5
OpDecorate %12 PerPrimitiveEXT
%7 = OpTypeArray %2 %4
%8 = OpTypePointer Output %7
%10 = OpVariable %8 Output
%11 = OpVariable %8 Output
%12 = OpVariable %8 Output
"""
_FRAGMENT = _TYPES + """
OpDecorate %20 Location 0
OpDecorate %21 Location 4
OpDecorate %22 Location 4
%7 = OpTypePointer Input %2
%8 = OpTypePointer Input %6
%9 = OpTypePointer Output %2
%20 = OpVariable %7 Input
%21 = OpVariable %8 Input
%22 = OpVariable %9 Output
"""


def test_fragment_primitive_array_links_only_the_matching_input():
    linked = primitive_link(_MESH, _FRAGMENT)
    header = 'OpCapability MeshShadingEXT\nOpExtension "SPV_EXT_mesh_shader"\n'
    expected = _FRAGMENT.replace("OpMemoryModel", header + "OpMemoryModel")
    expected = expected.replace(
        "OpDecorate %20", "OpDecorate %21 PerPrimitiveEXT\nOpDecorate %20"
    )
    assert linked == expected
    assert primitive_link(_MESH, linked) == linked
    no_primitive = _MESH.replace("PerPrimitiveEXT", "Flat")
    assert primitive_link(no_primitive, _FRAGMENT) == _FRAGMENT


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("OpDecorate %11 PerPrimitiveEXT", ""),
        ("OpDecorate %12 PerPrimitiveEXT", ""),
        ("OpDecorate %12 Location 5", "OpDecorate %12 Location 4"),
        ("OpTypeVector %1 3", "OpTypeVector %1 2"),
        ("OpTypeFloat 32", "OpTypeInt 32 1"),
        (
            "OpDecorate %11 PerPrimitiveEXT",
            "OpDecorate %11 PerPrimitiveEXT\nOpDecorate %11 Component 1",
        ),
    ],
)
def test_primitive_link_rejects_incomplete_or_incompatible_payloads(old, new):
    with pytest.raises(AssertionError):
        primitive_link(_MESH.replace(old, new), _FRAGMENT)


def test_explicit_fragment_primitive_cannot_bind_a_vertex_output():
    wrong = _FRAGMENT + "OpDecorate %20 PerPrimitiveEXT\n"
    with pytest.raises(AssertionError, match="incompatible primitive input"):
        primitive_link(_MESH, wrong)
