"""WGSL has each built-in value only as an input or output of some stages (WGSL section 13.3.1.1)."""

import pytest

import crosstl
from crosstl.translator.codegen.wgsl_stage_io import WGSLStageIOUnsupportedError

VERTEX = "shader S {{ {structs} vertex {{ {entry} }} }}"
FRAGMENT = "shader S {{ {structs} fragment {{ {entry} }} }}"
COMPUTE = """shader S {{ {structs} buffer float data[]; compute {{
    [numthreads(1, 1, 1)] {entry}
}} }}"""


def _translate(tmp_path, template, entry, structs=""):
    path = tmp_path / "stage.cgl"
    path.write_text(template.format(structs=structs, entry=entry))
    return crosstl.translate(str(path), backend="wgsl", format_output=False)


@pytest.mark.parametrize(
    "template, entry, structs, message",
    [
        (
            VERTEX,
            "vec4 main(vec3 p, uint s @ SV_SampleIndex) @ gl_Position { return vec4(p, float(s)); }",
            "",
            "parameter 's' to sample_index; WGSL has it only as a fragment shader input",
        ),
        (
            VERTEX,
            "vec4 main(vec3 p, bool f @ SV_IsFrontFace) @ gl_Position { return vec4(p, f ? 1.0 : 0.0); }",
            "",
            "parameter 'f' to front_facing",
        ),
        (
            FRAGMENT,
            "vec4 main(uint v @ SV_VertexID) @ gl_FragColor { return vec4(float(v)); }",
            "",
            "parameter 'v' to vertex_index; WGSL has it only as a vertex shader input",
        ),
        (
            VERTEX,
            "Out main(vec3 p) { Out o; o.position = vec4(p, 1.0); o.depth = 0.5; return o; }",
            "struct Out { vec4 position @ gl_Position; float depth @ SV_Depth; };",
            "output member Out.depth to frag_depth",
        ),
        (
            COMPUTE,
            "void main(uint v @ SV_VertexID) { data[0] = float(v); }",
            "",
            "compute entry-point parameter 'v' to vertex_index",
        ),
        (
            COMPUTE,
            "void main(uint layer @ SV_RenderTargetArrayIndex) { data[0] = float(layer); }",
            "",
            "no built-in value for system semantic SV_RenderTargetArrayIndex",
        ),
    ],
)
def test_misplaced_builtin_is_refused(tmp_path, template, entry, structs, message):
    with pytest.raises(WGSLStageIOUnsupportedError) as raised:
        _translate(tmp_path, template, entry, structs)
    assert message in str(raised.value)


def test_builtins_in_their_own_stage_are_kept(tmp_path):
    code = _translate(
        tmp_path,
        FRAGMENT,
        "vec4 main(uint s @ SV_SampleIndex, bool f @ SV_IsFrontFace) @ gl_FragColor "
        "{ return vec4(float(s), f ? 1.0 : 0.0, 0.0, 1.0); }",
    )
    assert "@builtin(sample_index)" in code and "@builtin(front_facing)" in code
