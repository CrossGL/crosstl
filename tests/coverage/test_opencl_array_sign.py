"""Exercise the four-element private array on each native device and PoCL."""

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

_NAMED = ("hlsl", "slang", "wgsl")


@pytest.mark.parametrize("language", ["glsl", "gles", *_NAMED])
def test_array_populates_four_private_floats_and_selects_one_at_runtime(language):
    feature = Feature(language, "type", "array", None, "OpTypeArray")
    source = probes.build(feature, language).source
    assert "outp[i] = values[iin[i] & 3];" in source
    if language == "wgsl":
        assert "var values: array<f32, 4>;" in source
        assert "for (var k = 0; k < 4; k++)" in source
        assert "bitcast<u32>(fin[i]) & 0x80000000u" in source
        assert "bitcast<u32>(fin[i] * f32(k))" in source
        assert (
            "values[k] = bitcast<f32>(select(product, signBit, (product & 0x7fffffffu) == 0u));"
            in source
        )
        return
    bits, as_float = (
        ("asuint", "asfloat")
        if language in _NAMED
        else ("floatBitsToUint", "uintBitsToFloat")
    )
    assert "float values[4];" in source
    assert "for (int k = 0; k < 4; k++)" in source
    assert f"{bits}(fin[i]) & 0x80000000u" in source
    assert f"{bits}(fin[i] * float(k))" in source
    assert f"values[k] = {as_float}(" in source
    assert "(product & 0x7fffffffu) == 0u ? signBit : product" in source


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
        **dict.fromkeys(_NAMED, "vulkan-lavapipe"),
    }
    rows = [
        runner.run_output(
            Feature(language, "type", "array", None, "OpTypeArray"), language
        )
        for language in devices
    ]
    for language in _NAMED:
        feature = Feature(language, "type", "array", None, "OpTypeArray")
        rows.append(runner.run_input(feature, language))
        rows.append(
            pairs.run_pair(feature, language, "glsl", replace(feature, language="glsl"))
        )
    results, used = execution.run(
        rows, ",".join(sorted(set(devices.values()))), workers=1
    )
    assert set(used) == set(devices.values())
    assert len(results) == len(rows)
    for row in results:
        assert (
            row.outcome == "supported" and row.runtime == devices[row.feature.language]
        ), row


@_LIVE
@pytest.mark.parametrize(
    "language,host",
    [
        ("glsl", vulkan_to_opencl),
        ("gles", opencl_from_gles),
        *((lang, vulkan_to_opencl) for lang in _NAMED),
    ],
    ids=["vulkan", "es", *_NAMED],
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
    assert "? signBit" in kernel
    unsigned = kernel.replace("? signBit", "? 0u")
    negative = kernel.replace("? signBit", "? 0x80000000u")
    # Flip only the sign of nonzero products before any correction. Copying
    # the input sign unconditionally would hide this wrong multiplication.
    flipped = kernel.replace(
        "uint product =", "uint product = (k == 0 ? 0u : 0x80000000u) ^"
    )
    index = "iin" if language in _NAMED else "b1"
    indexed = kernel.replace(f"{index}[i] & 3", f"{index}[i] & 2")
    assert flipped != kernel and indexed != kernel
    # A matching loss of the sign on both devices cannot supply a reference.
    changed = (
        source.replace("select(product, signBit,", "select(product, 0u,")
        if language == "wgsl"
        else source.replace("? signBit", "? 0u")
    )
    assert changed != source
    results, used = execution.run(
        [
            row,
            replace(row, sources=(source, unsigned)),
            replace(row, sources=(source, negative)),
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
    good, lost_sign, lost_positive, flipped_sign, lost_index, invalid = results
    assert set(used) == set(host.DEVICES)
    assert good.runtime == host.RUNTIME and good.outcome == "supported", good
    for result in (lost_sign, lost_positive, flipped_sign, lost_index):
        assert result.runtime == host.RUNTIME and result.outcome == "wrong", result
        assert execution.DIVERGED in result.detail
    mismatch = "Word 0: expected 0x80000000, got 0x00000000."
    assert mismatch in lost_sign.detail
    assert "Word 8: expected 0x00000000, got 0x80000000." in lost_positive.detail
    assert "Word 1: expected 0xbfa00000, got 0x3fa00000." in flipped_sign.detail
    assert "Word 1:" in lost_index.detail
    assert not invalid.runtime and mismatch in invalid.unrun, invalid
