"""GLSL buffer blocks called ``Output``, which helper functions of a stage with a result write."""

import re

import pytest

import crosstl

BLOCK = "layout(std430, binding = 0) buffer Output { float outp[]; };\n"
FRAGMENT = "#version 450\n" + BLOCK + """layout(location = 0) out vec4 color;
void keep(float value) { outp[1] = value; }
void main() { keep(gl_FragCoord.x); color = vec4(outp[0]); }
"""
INTERSECTION = (
    "#version 460\n#extension GL_EXT_ray_tracing : require\n"
    + BLOCK
    + "void main() { outp[0] = 1.0; }\n"
)


@pytest.mark.parametrize(
    ("source", "suffix", "helper"),
    [
        (FRAGMENT, ".frag", r"void keep\(float v\w*, device uchar ?\* ?output\)"),
        (INTERSECTION, ".rint", r"void main_report\(device uchar ?\* ?output\)"),
    ],
    ids=["fragment", "intersection"],
)
def test_a_block_called_output_is_not_the_result_of_the_stage(
    tmp_path, source, suffix, helper
):
    path = tmp_path / f"stage{suffix}"
    path.write_text(source)
    metal = crosstl.translate(str(path), backend="metal", format_output=False)
    assert re.search(helper, metal), metal
