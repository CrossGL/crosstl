"""A feature replay identifies which checks actually returned a verdict."""

from dataclasses import replace

from tools.coverage import __main__ as cli
from tools.coverage.model import PAIR, Feature, Result


def test_pair_replay_identifies_the_runtime_and_reference_for_the_source():
    feature = Feature("cuda", "compute", "shared-memory", None)
    pair = Result(feature, PAIR, "supported", into="wgsl")
    measured = replace(pair, runtime="webgpu-vulkan", reference="wgsl")
    prefix = "cuda to wgsl shared-memory supported"
    assert cli._feature_line(measured, False) == prefix
    assert cli._feature_line(pair, True) == prefix + " [compile only]"
    assert (
        cli._feature_line(measured, True)
        == prefix + " [runtime webgpu-vulkan, wgsl reference]"
    )
    reason = "on vulkan-lavapipe, its native probe did not run (invalid)\nVUID-StandaloneSpirv-None-10684"
    assert (
        cli._feature_line(replace(pair, unrun=reason), True)
        == prefix + " [compile only]: " + reason
    )


def test_row_replay_distinguishes_driver_linking_from_a_readback():
    feature = Feature("gles", "function", "sin", None)
    driver = "opengles-llvmpipe"
    linked = Result(feature, "input", "supported", linked=driver)
    checked = replace(linked, runtime=driver)
    rejected = replace(linked, outcome="wrong", detail="driver rejected output")
    prefix = "gles input sin"
    assert (
        cli._feature_line(linked, True)
        == f"{prefix} supported [link check {driver}, no readback]"
    )
    assert (
        cli._feature_line(checked, True)
        == f"{prefix} supported [runtime {driver}, link check {driver}]"
    )
    assert (
        cli._feature_line(rejected, True)
        == f"{prefix} wrong [link check {driver}]: driver rejected output"
    )
    assert (
        cli._feature_line(rejected, False) == f"{prefix} wrong: driver rejected output"
    )
