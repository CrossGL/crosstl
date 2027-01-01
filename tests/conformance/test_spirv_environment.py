"""A translated SPIR-V module must target the environment used to assemble it."""

import shutil

import pytest

from . import runner
from .cases import BY_ID


@pytest.mark.parametrize(
    "environment, version",
    [("vulkan1.1", "1.0"), ("vulkan1.2", "1.5"), ("vulkan1.3", "1.6")],
)
def test_translated_spirv_targets_the_assembler_environment(
    tmp_path, environment, version
):
    case = BY_ID["h_denorm"]
    artifact, result = runner.translate(
        case, "spirv", "translated", tmp_path, environment=environment
    )
    assert result["status"] == "translated", result
    assert result["sourceOptions"] == case.source_options
    assert f"; Version: {version}\n" in artifact.read_text()


def test_environment_is_not_a_backend_override(tmp_path):
    case = BY_ID["h_denorm"]
    original, _ = runner.translate(case, "glsl", "translated", tmp_path / "default")
    for route, target, expected in [
        ("translated", "glsl", original),
        ("reference", "hlsl", case.src),
    ]:
        artifact, _ = runner.translate(
            case, target, route, tmp_path, environment="vulkan1.3"
        )
        assert artifact.read_bytes() == expected.read_bytes()


@pytest.mark.parametrize("environment", ["vulkan1.2", "vulkan1.3"])
def test_run_suite_validates_both_spirv_configurations(tmp_path, environment):
    if not all(shutil.which(tool) for tool in ("spirv-as", "spirv-val")):
        pytest.skip("SPIRV-Tools are required")
    records = runner.run_suite(
        [BY_ID["g_add_wrap"]],
        ["spirv"],
        ["strict", "relaxed"],
        {},
        tmp_path,
        environment=environment,
    )
    assert len(records) == 2
    for record in records:
        assert record["environment"] == environment
        assert record["outcome"] == "compiled-only", record
        assert [step["status"] for step in record["validation"]] == [
            "accepted",
            "accepted",
        ]
