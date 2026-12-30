"""Exercise the GLSL private array on each native device and PoCL."""

import os
from dataclasses import replace

import pytest

from tools.coverage import (
    execution,
    opencl_from_gles,
    pairs,
    probes,
    runner,
    vulkan_to_opencl,
)
from tools.coverage.model import Feature


@pytest.mark.parametrize("language", ["glsl", "gles"])
def test_array_populates_four_private_floats_and_selects_one_at_runtime(language):
    feature = Feature(language, "type", "array", None, "OpTypeArray")
    source = probes.build(feature, language).source
    assert "float values[4];" in source
    assert "for (int k = 0; k < 4; k++)" in source
    assert "floatBitsToUint(fin[i]) & 0x80000000u" in source
    assert "floatBitsToUint(fin[i] * float(k))" in source
    assert "values[k] = uintBitsToFloat(" in source
    assert "(product & 0x7fffffffu) == 0u ? signBit : product" in source
    assert "outp[i] = values[iin[i] & 3];" in source


_LIVE = pytest.mark.skipif(
    not os.getenv("CROSSTL_COVERAGE_CHECK_OPENCL"),
    reason="requires lavapipe, llvmpipe and PoCL",
)


@_LIVE
def test_crossgl_output_preserves_the_same_array_words(monkeypatch):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    devices = {
        "glsl": "opengl-llvmpipe",
        "gles": "opengles-llvmpipe",
        "spirv": "vulkan-lavapipe",
    }
    rows = [
        runner.run_output(
            Feature(language, "type", "array", None, "OpTypeArray"), language
        )
        for language in devices
    ]
    results, used = execution.run(rows, ",".join(devices.values()), workers=1)
    assert set(used) == set(devices.values())
    for row in results:
        assert (
            row.outcome == "supported" and row.runtime == devices[row.feature.language]
        ), row


@_LIVE
@pytest.mark.parametrize(
    "language,host",
    [("glsl", vulkan_to_opencl), ("gles", opencl_from_gles)],
    ids=["vulkan", "es"],
)
def test_array_signed_zero_and_nonzero_slots_reach_pocl(monkeypatch, language, host):
    monkeypatch.setenv("CROSSTL_CONFORMANCE_MESA", "host")
    feature = Feature(language, "type", "array", None, "OpTypeArray")
    row = pairs.run_pair(
        feature, language, "opencl", replace(feature, language="opencl")
    )
    assert execution.executable(row), row
    source, kernel = row.sources
    assert source == probes.build(feature, language).source
    assert "? signBit" in source and "? signBit" in kernel
    unsigned = kernel.replace("? signBit", "? 0u")
    # Flip only the sign of nonzero products before any correction. Copying
    # the input sign unconditionally would hide this wrong multiplication.
    flipped = kernel.replace(
        "uint product =", "uint product = (k == 0 ? 0u : 0x80000000u) ^"
    )
    indexed = kernel.replace("b1[i] & 3", "b1[i] & 2")
    assert flipped != kernel and indexed != kernel
    # A matching loss of the sign on both devices cannot supply a reference.
    changed = source.replace("? signBit", "? 0u")
    results, used = execution.run(
        [
            row,
            replace(row, sources=(source, unsigned)),
            replace(row, sources=(source, flipped)),
            replace(row, sources=(source, indexed)),
            replace(
                row,
                sources=(changed, unsigned),
                direct=replace(row.direct, source=changed),
            ),
        ],
        host.RUNTIME,
        workers=1,
    )
    good, lost_sign, flipped_sign, lost_index, invalid = results
    assert set(used) == set(host.DEVICES)
    assert good.runtime == host.RUNTIME and good.outcome == "supported", good
    for result in (lost_sign, flipped_sign, lost_index):
        assert result.runtime == host.RUNTIME and result.outcome == "wrong", result
        assert execution.DIVERGED in result.detail
    mismatch = "Word 0: expected 0x80000000, got 0x00000000."
    assert mismatch in lost_sign.detail
    assert "Word 1: expected 0xbfa00000, got 0x3fa00000." in flipped_sign.detail
    assert "Word 1:" in lost_index.detail
    assert not invalid.runtime and mismatch in invalid.unrun, invalid
