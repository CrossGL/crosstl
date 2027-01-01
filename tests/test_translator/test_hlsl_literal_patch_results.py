"""Hull patch results built by a helper must preserve their field and index mapping."""

import pytest

import crosstl

_SOURCE = """shader PatchLevels {
    struct Factors {
        float sides[3];
        float center;
    }
    tessellation_control {
        layout(vertices = 3) out;
        float4 points[3] @input @location(0);
        uint gl_InvocationID @input @gl_InvocationID;
        float4 scaled[3] @output @location(0);
        float gl_TessLevelOuter[4] @output @gl_TessLevelOuter @patch;
        float gl_TessLevelInner[2] @output @gl_TessLevelInner @patch;
        void main() @domain("tri") @partitioning("fractional_even") @outputtopology("triangle_cw") {
            uint lane = gl_InvocationID;
            scaled[gl_InvocationID] = points[lane] * 2.0;
            barrier();
            if (gl_InvocationID == 0) {
                Factors levels = factors(lane);
                gl_TessLevelOuter[2] = levels.sides[0];
                gl_TessLevelOuter[0] = levels.sides[1];
                gl_TessLevelOuter[1] = levels.center;
                gl_TessLevelInner[0] = levels.sides[2];
            }
        }
    }
    Factors factors(uint unused) {
        Factors values;
        values.sides[2] = 3.5;
        values.center = 4.5;
        values.sides[0] = 1.5;
        values.sides[1] = 2.5;
        return values;
    }
}
"""


def _translate(tmp_path, source, target):
    path = tmp_path / "control.cgl"
    path.write_text(source)
    return crosstl.translate(str(path), backend=target, format_output=False)


@pytest.mark.parametrize("target", ("directx", "slang"))
def test_literal_result_preserves_reordered_fields(tmp_path, target):
    code = _translate(tmp_path, _SOURCE, target)
    assert "HullPatchState" not in code and "OutputPatch" not in code
    assert "factors(lane)" not in code
    assert "result.tessLevelOuter[0] = 2.5;" in code
    assert "result.tessLevelOuter[1] = 4.5;" in code
    assert "result.tessLevelOuter[2] = 1.5;" in code
    assert "result.tessLevelInner[0] = 3.5;" in code
    assert code.count("* 2.0") == 1


@pytest.mark.parametrize(
    "before,after",
    [
        ("factors(lane)", "factors(lane + 1u)"),
        ("factors(uint unused)", "factors(inout uint unused)"),
        ("values.center = 4.5;", "values.center = float(unused);"),
        ("values.center = 4.5;", "values.center += 4.5;"),
        ("values.center = 4.5;", "values.sides[0] = 4.5;"),
        ("values.center = 4.5;", ""),
        ("values.sides[2]", "values.sides[unused]"),
        ("return values;", "values.center = 5.0; return values;"),
        ("levels.sides[2]", "levels.sides[0]"),
        ("levels.sides[2]", "levels.sides[lane]"),
        ("levels.center;", "levels.center + 2.0;"),
        ("float center;", "int center;"),
        ("gl_InvocationID == 0", "gl_InvocationID == 1"),
    ],
)
def test_dynamic_or_ambiguous_struct_keeps_patch_replay(tmp_path, before, after):
    source = _SOURCE.replace(before, after)
    assert source != _SOURCE
    code = _translate(tmp_path, source, "directx")
    assert "HullPatchState" in code and "OutputPatch" in code
    assert "for (int invocation = 0;" in code
