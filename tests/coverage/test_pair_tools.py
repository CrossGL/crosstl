"""Compiler provenance for the two ends of an executed translation."""

from dataclasses import replace

import pytest

from tools.coverage import report, validators
from tools.coverage.model import PAIR, Feature, Result

VULKAN = "vulkan-lavapipe"
MIXED = "webgpu-vulkan-to-vulkan-lavapipe"
SPIRV_TOOLS = {"spirv-as", "spirv-val", "spirv-dis"}


def _tools(monkeypatch, result):
    monkeypatch.setattr(validators, "version", lambda name: name + " v1")
    data = report.build(
        [result],
        [result.into],
        [],
        execute=True,
        cells=[(result.feature.language, result.into)],
    )
    saved = report.loads(report.dumps(data))
    assert saved["pairs"][0]["validator"] == validators.TOOLS[result.into]
    return saved["validators"]


@pytest.mark.parametrize(
    ("source", "runtime", "extra"),
    [
        ("slang", VULKAN, {"slangc"}),
        ("rust", VULKAN, {"rust-gpu"}),
        ("wgsl", VULKAN, {"naga"}),
        ("wgsl", MIXED, {"naga", "tint"}),
        ("spirv", VULKAN, set()),
    ],
)
def test_a_single_target_report_keeps_the_compilers_of_a_measured_pair(
    monkeypatch, source, runtime, extra
):
    result = Result(
        Feature(source, "compute", "shared-memory", None),
        PAIR,
        "supported",
        into="gles",
    )
    baseline = {"glslangValidator"}
    assert set(_tools(monkeypatch, result)) == baseline
    needed = baseline | SPIRV_TOOLS | extra
    measured = replace(result, runtime=runtime)
    versions = {name: name + " v1" for name in needed}
    assert _tools(monkeypatch, measured) == versions
    assert _tools(monkeypatch, replace(measured, outcome="wrong")) == versions


def test_native_success_before_a_dispatch_error_records_the_pair_compilers(monkeypatch):
    result = Result(
        Feature("gles", "function", "ceil", None),
        PAIR,
        "supported",
        into="hlsl",
        runtime_failures={VULKAN: "timeout"},
    )
    reference = _tools(monkeypatch, replace(result, runtime_failures={}))
    assert set(_tools(monkeypatch, result)) - set(reference) == {
        "glslangValidator",
        "spirv-as",
        "spirv-val",
    }


def test_an_unexecuted_source_and_a_direct_webgpu_readback_add_no_compilers(
    monkeypatch,
):
    result = Result(
        Feature("cuda", "compute", "shared-memory", None),
        PAIR,
        "supported",
        into="wgsl",
        reference="wgsl",
    )
    baseline = _tools(monkeypatch, result)
    dawn = _tools(monkeypatch, replace(result, runtime="webgpu-vulkan"))
    assert baseline == dawn
    compared = _tools(monkeypatch, replace(result, runtime=VULKAN))
    assert "nvcc" not in compared
    assert set(compared) == set(baseline) | SPIRV_TOOLS
