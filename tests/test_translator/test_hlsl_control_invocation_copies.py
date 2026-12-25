"""Control stages that copy ``gl_InvocationID`` to a local, in HLSL output.

``uint id = uint(gl_InvocationID); outPosition[id] = ...`` writes the invocation's own point. HLSL output took it for
another point's and refused it; each Rust control shader has this form, as ``invocation_id`` is a ``u32``.
"""

import shutil

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_glsl_tessellation import (
    HlslTessellationStageError,
)
from tests.test_translator.test_slang_value_resizes import run_tool

CONTROL = """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
void other(inout int value) {{ value += 1; }}
void main() {{
{body}
    gl_TessLevelOuter[0] = 2.0;
    gl_TessLevelOuter[1] = 2.0;
    gl_TessLevelOuter[2] = 2.0;
    gl_TessLevelInner[0] = 3.0;
}}
"""
COPIES = """
    const uint id = uint(gl_InvocationID);
    int same = int(id);
    int later;
    later = same;
    float weight = float(id) + float(min(same, 2));
    outPosition[uint(id)] = position[uint(id)] * 2.0;
    outPosition[same].x += weight;
    outPosition[later].y = 1.0;
    gl_out[id].gl_Position = position[id];
"""


def _translate(tmp_path, body):
    path = tmp_path / "program.tesc"
    path.write_text(CONTROL.format(body=body), encoding="utf-8")
    return crosstl.translate(str(path), backend="directx", format_output=False)


def test_a_copy_of_the_invocation_id_selects_its_own_point(tmp_path):
    code = _translate(tmp_path, COPIES)
    assert "SV_OutputControlPointID" in code, code
    if shutil.which("dxc") is not None:
        shader = tmp_path / "program.hlsl"
        shader.write_text(code, encoding="utf-8")
        output = str(tmp_path / "program.dxil")
        run_tool(["dxc", "-T", "hs_6_0", "-E", "HSMain", str(shader), "-Fo", output])


@pytest.mark.parametrize(
    "body",
    [
        "    int id = 2 - gl_InvocationID; outPosition[id] = position[0];",
        "    int id = gl_InvocationID; id++; outPosition[id] = position[0];",
        "    int id = gl_InvocationID; id = 0; outPosition[id] = position[0];",
        "    int id = gl_InvocationID; id += 1; outPosition[id] = position[0];",
        "    int id = gl_InvocationID; other(id); outPosition[id] = position[0];",
        "    int a = 1, id = gl_InvocationID; int b = a; outPosition[b] = position[id];",
        "    int id; frexp(position[0].x, id); outPosition[id] = position[0];",
    ],
    ids=["computed", "increment", "set", "compound", "out", "other", "builtin"],
)
def test_another_index_is_refused(tmp_path, body):
    with pytest.raises(HlslTessellationStageError, match="other than its own"):
        _translate(tmp_path, body)
