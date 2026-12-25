"""GLSL output of structures with pointer members, which GLSL cannot declare."""

import pytest

import crosstl
from crosstl.translator.codegen.glsl_pointer_structures import drop_pointer_structures
from crosstl.translator.codegen.glsl_refusals import OpenGLLoweringRefused
from tools.coverage import validators

ARGUMENTS = """#include <metal_stdlib>
using namespace metal;
struct Mesh { device uint* indices; constant float* weights; float scale; };
struct Scene { constant Mesh* meshes; };
struct Varying { float4 position [[position]]; };
vertex Varying corner(uint id [[vertex_id]], constant float4* places [[buffer(0)]]) {
    Varying out;
    out.position = places[id];
    return out;
}
kernel void weigh(device float* out [[buffer(0)]], constant Mesh& mesh [[buffer(1)]],
                  uint id [[thread_position_in_grid]]) {
    out[id] = mesh.weights[id] * mesh.scale;
}
"""


@pytest.mark.parametrize("backend", ["opengl", "gles"])
@pytest.mark.parametrize("entry, stage", [("corner", "vertex"), ("weigh", "compute")])
def test_an_entry_point_leaves_out_the_structures_of_pointers(
    tmp_path, backend, entry, stage
):
    path = tmp_path / "scene.metal"
    path.write_text(ARGUMENTS)
    generated = crosstl.translate(
        str(path), backend=backend, entry_point=entry, format_output=False
    )
    assert "*  " not in generated and "uint* indices" not in generated
    assert "struct Mesh {" not in generated
    assert "struct Scene {" not in generated
    if validators.available("glsl"):
        verdict = validators.validate("glsl", generated, stage)
        assert verdict.accepted, verdict.log


def test_only_unused_structures_of_pointers_are_left_out():
    kept = "struct Plain {\n    vec4 colour;\n};\n\n"
    code = (
        "struct Leaf {\n    uint* data;\n};\n\n"
        + kept
        + "struct Tree {\n    Leaf leaf;\n    Plain plain;\n};\n\n"
        "// Leaf and Tree are named here alone.\nvoid main() {\n    Plain p;\n}\n"
    )
    left = drop_pointer_structures(code, OpenGLLoweringRefused)
    assert kept in left
    assert "struct Leaf" not in left and "struct Tree" not in left


def test_a_used_structure_of_pointers_is_refused():
    code = (
        "struct Leaf {\n    uint* data;\n};\n\n"
        "struct Tree {\n    Leaf leaf;\n};\n\nvoid main() {\n    Tree t;\n}\n"
    )
    with pytest.raises(
        OpenGLLoweringRefused, match="member 'data' of structure 'Leaf'"
    ):
        drop_pointer_structures(code, OpenGLLoweringRefused)
