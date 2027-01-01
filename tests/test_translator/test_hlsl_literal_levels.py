"""Recognize complete, independent constant factors without replaying the point shader."""

import re

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_glsl_tessellation import HlslTessellationStageError

_SOURCE = """#version 460
layout(vertices = 3) out;
layout(location = 0) in vec4 position[];
layout(location = 0) out vec4 outPosition[];
void main() {
    int id = gl_InvocationID;
    outPosition[gl_InvocationID] = position[gl_InvocationID] * float(gl_InvocationID - 1);
    if (id == 0) {
        gl_TessLevelOuter[2] = 4.0;
        gl_TessLevelInner[0] = 2.5;
        gl_TessLevelOuter[1] = 1.5;
        gl_TessLevelOuter[0] = 0.5;
    }
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "control.tesc"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("directx", "slang"))
@pytest.mark.parametrize("guard", ("id == 0", "0 == gl_InvocationID", ""))
def test_literal_levels_do_not_replay_the_control_point(tmp_path, target, guard):
    if guard:
        source = _SOURCE.replace("id == 0", guard)
    else:
        source = _SOURCE.replace("if (id == 0) {", "").replace("    }\n", "")
    code = _translate(tmp_path, source, target)
    assert "HullPatchState" not in code and "main_invocation" not in code
    assert "OutputPatch" not in code and "for (" not in code
    assert "patch[int(invocationID)].position" in code
    # Subtraction wraps, then converts the signed result to float. Lane
    # zero must yield -1.0 despite SV_OutputControlPointID being unsigned.
    signed = (
        "float(int((uint(int(invocationID)) - 1u)))"
        if target == "directx"
        else "float(asint(asuint(int(invocationID)) - 1u))"
    )
    assert signed in code
    assert code.count("controlPoint.outPosition =") == 1
    for member, value in (
        ("Outer[0]", "0.5"),
        ("Outer[1]", "1.5"),
        ("Outer[2]", "4.0"),
        ("Inner[0]", "2.5"),
    ):
        assert code.count(f"result.tessLevel{member} = {value};") == 1


@pytest.mark.parametrize(
    "before,after",
    [
        ("id == 0", "id == 1"),
        ("if (id == 0)", "id += 1;\n    if (id == 0)"),
        ("if (id == 0)", "if (id == 1) return;\n    if (id == 0)"),
        ("if (id == 0)", "gl_TessLevelInner[0] = 2.5;\n    if (id == 0)"),
        ("float(gl_InvocationID - 1)", "gl_TessLevelInner[0]"),
        ("= 4.0;", "= float(id + 4);"),
        ("= 4.0;", "+= 4.0;"),
        ("Outer[2]", "Outer[1]"),
        ("Outer[2]", "Outer[3]"),
        ("    }\n}", "    } else { gl_TessLevelInner[0] = 1.0; }\n}"),
        ("    }\n}", "    }\n    outPosition[gl_InvocationID].x = 2.0;\n}"),
    ],
)
def test_unproven_factors_keep_the_original_invocations(tmp_path, before, after):
    source = _SOURCE.replace(before, after)
    assert source != _SOURCE
    code = _translate(tmp_path, source, "directx")
    assert "HullPatchState" in code
    assert "OutputPatch<HullOutput, 3>" in code
    assert re.search(r"for \(int invocation = 0; .*invocation < 3", code)


def test_dynamic_index_still_needs_a_domain(tmp_path):
    source = _SOURCE.replace("Outer[2]", "Outer[id + 2]")
    with pytest.raises(HlslTessellationStageError) as error:
        _translate(tmp_path, source, "directx")
    assert error.value.reason_code == "domain"


@pytest.mark.parametrize("target", ("directx", "slang"))
@pytest.mark.parametrize("outer,inner", ((2, 0), (4, 2)))
def test_literal_levels_follow_the_active_domain(tmp_path, target, outer, inner):
    source = _SOURCE.replace("vertices = 3", f"vertices = {outer}")
    prefix = source.split("        gl_TessLevelOuter")[0]
    factors = [
        f"gl_TessLevel{kind}[{i}] = {i+1}.0;"
        for kind, count in (("Outer", outer), ("Inner", inner))
        for i in range(count)
    ]
    code = _translate(tmp_path, prefix + "\n".join(factors) + "\n }\n}", target)
    assert "HullPatchState" not in code
    assert code.count("result.tessLevelOuter[") == outer
    assert code.count("result.tessLevelInner[") == inner
