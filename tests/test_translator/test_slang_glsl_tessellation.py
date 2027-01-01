"""Slang output of GLSL-form tessellation stages, in the hull and domain form HLSL output takes.

Slang output refused the unsized per-vertex arrays and the ``gl_TessLevel`` built-ins of these stages.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

import crosstl
from crosstl.translator.codegen.hlsl_glsl_tessellation import (
    HlslTessellationStageError,
)
from tests.test_translator.test_hlsl_glsl_tessellation import (
    DXC_CASES,
    QUAD_CONTROL,
    QUAD_EVALUATION,
    REFUSED_CONTROL,
)

_STAGES = {"hs": "hull", "ds": "domain"}


def _slang(tmp_path, source, suffix):
    path = tmp_path / f"shader{suffix}"
    path.write_text(source, encoding="utf-8")
    return crosstl.translate(str(path), backend="slang", format_output=False)


def test_control_stage_becomes_a_hull_shader(tmp_path):
    code = _slang(tmp_path, QUAD_CONTROL, ".tesc")
    assert '[domain("quad")]' in code
    assert "[outputcontrolpoints(4)]" in code
    assert re.search(r"\w+\(InputPatch<HullInput, 4> patch", code)
    assert "float tessLevelOuter[4] : SV_TessFactor;" in code
    assert "gl_TessLevel" not in code and "gl_InvocationID" not in code


def test_domain_stage_reads_the_primitive_number(tmp_path):
    code = _slang(tmp_path, QUAD_EVALUATION, ".tese")
    primitive = re.search(r"uint (\w+)\s*:\s*SV_PrimitiveID", code)
    assert primitive, code
    assert f"output.primitive = int({primitive[1]});" in code


@pytest.mark.skipif(shutil.which("slangc") is None, reason="slangc is not installed")
@pytest.mark.parametrize("target", ["hlsl", "spirv"])
@pytest.mark.parametrize(
    "source, suffix, entries",
    [case[1:] for case in DXC_CASES],
    ids=[case[0] for case in DXC_CASES],
)
def test_slangc_compiles_every_stage(tmp_path, source, suffix, entries, target):
    code = _slang(tmp_path, source, suffix)
    if target == "spirv" and source == QUAD_CONTROL and "SV_PrimitiveID" in code:
        # slangc 2026.20 takes only the two patches as parameters of a patch-constant function for SPIR-V (E57002).
        pytest.skip("slangc rejects the primitive number on a patch-constant function")
    path = tmp_path / "out.slang"
    path.write_text(code, encoding="utf-8")
    for profile, _ in entries:
        stage = _STAGES[profile[:2]]
        declared = re.search(
            rf'\[shader\("{stage}"\)\]\s*(?:\[[^\n]*\]\s*)*\w+ (\w+)\(', code
        )
        assert declared, f"no {stage} entry point in:\n{code}"
        entry = declared.group(1)
        result = subprocess.run(
            ["slangc", str(path), "-target", target, "-entry", entry]
            + ["-stage", stage, "-o", str(tmp_path / "out.bin")],
            capture_output=True,
            text=True,
        )
        assert result.returncode == 0, f"{result.stderr}\n{code}"
        if (
            target == "spirv"
            and source == QUAD_EVALUATION
            and shutil.which("spirv-dis")
        ):
            assembly = subprocess.check_output(
                ["spirv-dis", "--raw-id", str(tmp_path / "out.bin")], text=True
            )
            assert "BuiltIn PrimitiveId" in assembly


@pytest.mark.parametrize("reason", sorted(REFUSED_CONTROL))
def test_refusals_name_slang(tmp_path, reason):
    with pytest.raises(HlslTessellationStageError) as raised:
        _slang(tmp_path, REFUSED_CONTROL[reason], ".tesc")
    assert "slang-glsl-tessellation-unsupported" in str(raised.value.code)
