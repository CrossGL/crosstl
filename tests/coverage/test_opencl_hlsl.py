"""Retain the direct OpenCL C to HLSL check for the full input catalog, outside both scores and the matrix."""

import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor

import pytest

from tools.coverage import (
    decorations,
    features,
    placeholders,
    probes,
    runner,
    validators,
)


def _check(feature):
    probe = probes.build(feature, "opencl")
    native = validators.validate("opencl", probe.source, feature.stage, probe.entry)
    if not native.accepted:
        return "untested", validators.first_error(native.log, "opencl")
    try:
        hlsl = runner.translate(probe.source, probe.suffix, "directx", "opencl")
    except runner.Refused as error:
        return "refused", str(error)
    except runner.Broken as error:
        return "wrong", str(error)
    # DXC compiles a print only to SPIR-V, as for HLSL's own probe of it.
    target = validators.HLSL_SPIRV if feature.name == "printf" else ""
    verdict = validators.validate("hlsl", hlsl, feature.stage, target=target)
    if not verdict.accepted:
        return "wrong", validators.first_error(verdict.log, "hlsl")
    comment = placeholders.placeholder(hlsl)
    if comment:
        return "wrong", placeholders.detail(comment)
    lost = decorations.lost(feature, "hlsl", hlsl, imported="opencl")
    if lost:
        return "wrong", lost
    return "supported", ""


@pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="the full DXC check runs in the Linux Coverage job with its pinned feature sources",
)
def test_dxc_checks_every_translated_opencl_input():
    # Even a feature with no partner in the HLSL row may translate through a helper.
    assert validators.available("opencl") and validators.available("hlsl")
    catalog = features.load("opencl", offline=True)
    assert catalog
    # A device test may already have started PoCL worker threads. Start fresh interpreters for translation.
    with ProcessPoolExecutor(
        max_workers=4, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        results = list(pool.map(_check, catalog, chunksize=4))
    counts = dict.fromkeys(("supported", "refused", "untested", "wrong"), 0)
    failures = []
    for feature, (outcome, detail) in zip(catalog, results):
        counts[outcome] += 1
        if outcome in {"wrong", "untested"}:
            failures.append(f"{feature.name}: {detail}")
    print(f"OpenCL C to HLSL compatibility across {len(catalog)} probes: {counts}")
    assert not failures, "\n".join(failures)
