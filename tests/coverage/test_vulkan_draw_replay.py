"""An incomplete replay cannot reuse a Vulkan graphics comparison."""

from dataclasses import replace

import pytest

from tools.coverage import execution, report, vulkan_draws
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

RUNTIME = "vulkan-lavapipe"


def _measured():
    feature = construct_feature("rust", "ray-callable-data")
    return Result(
        feature,
        "input",
        "supported",
        sources=("original", "translation"),
        validator="rust-gpu",
        linked="separate link",
        runtime=RUNTIME,
    )


@pytest.mark.parametrize("target", ["", "hlsl"])
def test_replay_needs_both_sources_and_the_same_profiles(target):
    row = _measured()
    if target:
        row = replace(row, into=target, direction=PAIR)
    assert vulkan_draws.accepts(row) and execution.executable(row)
    invalid = [
        replace(row, sources=()),
        replace(row, sources=row.sources[:1]),
        replace(row, feature=replace(row.feature, target="")),
    ]
    if target:
        invalid.append(replace(row, partner_target="other"))
    assert not any(execution.executable(item) for item in invalid)
    replayed, used = execution.run(invalid, RUNTIME, workers=1)
    assert not used
    for prior, current in zip(invalid, replayed, strict=True):
        assert prior.runtime == RUNTIME
        assert not current.runtime and current.unrun
        assert current.validator == prior.validator and current.linked == prior.linked
        assert current.outcome == "supported"
        assert "runtime" not in report._verdict(current)


def test_an_ineligible_draw_does_not_erase_independent_evidence():
    stale = replace(_measured(), sources=(), runtime_failures={"d3d12-warp": "timeout"})
    elsewhere = [
        replace(stale, runtime="opengl-llvmpipe"),
        replace(stale, runtime="vulkan-lavapipe-to-opengles-llvmpipe"),
        replace(stale, outcome="wrong", detail="previously measured failure"),
        replace(stale, feature=replace(stale.feature, stage="compute")),
    ]
    replayed, used = execution.run([stale, *elsewhere], "none", workers=1)
    assert not used
    assert not replayed[0].runtime
    assert replayed[0].runtime_failures == stale.runtime_failures
    assert replayed[1:] == elsewhere
