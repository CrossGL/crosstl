"""Translate a Metal program with graphics entries and give each artifact to the target's compiler."""

import crosstl
from tests.conformance.corpus import checks
from tests.metal_compiler import compile_where_available
from tools.coverage import validators

CHECKED = {"directx": "hlsl", "opengl": "glsl", "vulkan": "spirv"}
GRAPHICS_TARGETS = ("metal", "directx", "opengl", "vulkan", "wgsl", "slang")


def _stage(artifact):
    stage = getattr(artifact, "stage", None)
    return getattr(stage, "value", stage)


def _accept(tmp_path, code, target, stages):
    if target == "metal":
        compile_where_available(tmp_path, code)
        return
    if target in CHECKED:
        path = tmp_path / f"checked.{CHECKED[target]}"
        path.write_text(code, encoding="utf-8")
        result = checks.check(path, CHECKED[target], stages)
        assert result["verdict"] in {"accepted", "unavailable"}, result["log"] + code
        return
    for stage in stages:
        if validators.available(target):
            result = validators.validate(target, code, stage)
            assert result.accepted, result.log + code


def compiled(tmp_path, source, target, stages=("fragment",)):
    """The artifacts of ``source`` as text; those that the target's compiler refuses fail the test."""
    path = tmp_path / "program.metal"
    path.write_text(source, encoding="utf-8")
    codes = []
    for artifact in crosstl.translate_artifacts(path, target, format_output=False):
        stage = _stage(artifact)
        _accept(tmp_path, artifact.code, target, [stage] if stage else list(stages))
        codes.append(artifact.code)
    return codes
