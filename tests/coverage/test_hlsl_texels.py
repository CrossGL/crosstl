"""HLSL's read-only typed buffer and the equivalent WGSL storage input."""

import os
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, hlsl_texels, lowering, probes, runner, validators
from tools.coverage.model import PAIR, Param, Result, Signature, Type
from tools.coverage.storage_probes import buffer_probe

LOAD = hlsl_texels.LOAD
PAIR_LOAD = Result(LOAD, PAIR, "supported", into="wgsl")


def test_only_a_read_only_hlsl_float4_load_uses_the_texel_upload():
    probe = buffer_probe(PAIR_LOAD)
    assert probe.slots(False) == (0, 1)
    assert probe.slots(True) == (0, 4, 1)
    assert not probe.writable_inputs
    assert not buffer_probe(PAIR_LOAD, via_spirv=False)
    for other in (
        replace(PAIR_LOAD, direction="input", into=""),
        replace(PAIR_LOAD, direction="output", into=""),
        replace(PAIR_LOAD, reference="hlsl"),
        replace(PAIR_LOAD, into="rust"),
        replace(PAIR_LOAD, partner_target="hlsl"),
        replace(PAIR_LOAD, storage_offset=1),
    ):
        assert not buffer_probe(other)
    for other in (
        replace(LOAD, language="slang"),
        replace(LOAD, category="function"),
        replace(LOAD, name="RWBuffer.Load"),
        replace(LOAD, stage="fragment"),
        replace(LOAD, signature=Signature(Type("float"), LOAD.signature.params)),
        replace(
            LOAD, signature=Signature(LOAD.signature.result, (Param(Type("uint")),))
        ),
    ):
        assert not buffer_probe(replace(PAIR_LOAD, feature=other))


def test_all_texels_and_words_have_an_independent_host_check():
    probe = buffer_probe(PAIR_LOAD)
    (indices,) = probe.inputs()
    assert indices.dtype == np.int32
    assert sorted(indices) == list(range(probe.threads)) and len(indices) == 64
    assert np.all(indices != np.arange(64))
    _, (uploaded, storage) = probe.translated((indices,))
    assert np.array_equal(uploaded, indices)
    # The conformance harness stores RGBA32F texels of ordinal zero in this order.
    components = 0.0625 + 0.125 * ((np.arange(256) * 7) % 61)
    assert storage.dtype == np.float32 and np.array_equal(storage, components)
    expected = (
        components.reshape(64, 4)[indices].astype(np.float32).ravel().view(np.uint32)
    )
    assert probe.check_native(expected)[0]
    assert not probe.check_native(expected[:-1])[0]
    assert not probe.check_native(expected.view(np.float32))[0]
    assert not probe.check_native(storage.view(np.uint32))[0]
    for i in range(probe.out_count):
        damaged = expected.copy()
        damaged[i] ^= 1
        ok, why = probe.check_native(damaged)
        assert not ok
        assert f"lane {i//4}, texel {indices[i//4]}, component {i%4}" in why["reason"]


def test_a_skipped_texel_probe_cannot_reuse_an_earlier_runtime():
    source = probes.build(LOAD, "hlsl").source
    old = replace(
        PAIR_LOAD,
        validator="naga",
        sources=(source, "untested"),
        runtime="vulkan-lavapipe",
    )
    (again,), used = execution.run([old], runtimes="none")
    assert not used and not again.runtime
    assert again.validator == "naga"


def test_both_buffer_load_observations_need_complete_device_evidence():
    probe = buffer_probe(PAIR_LOAD)
    data = probe.inputs()
    _, (indices, storage) = probe.translated(data)
    good = storage.reshape(64, 4)[indices].ravel().view(np.uint32)
    host = "vulkan-lavapipe"
    native, translated = cases = ("00000-native", "00000-translated")
    records = [
        dict(
            case=case,
            runtime=host,
            outcome="preserved",
            inputUnchanged=True,
            numericalMatch=True,
            outputGuardIntact=True,
            execution=dict(runtime=host, status="executed", device="llvmpipe"),
        )
        for case in cases
    ]
    outputs = {case: good for case in cases}

    def judge(rows, words, rebound=""):
        return execution._judge(
            PAIR_LOAD, *rows, words, False, rebound, True, None, None, 0
        )

    assert judge(records, outputs).runtime == host
    assert not judge(records, outputs, "skipped").runtime
    refused = judge((records[0], {"outcome": "interface-changed"}), {native: good})
    assert not refused.runtime and "did not run" in refused.unrun
    for role, case in enumerate(cases):
        for damaged in [good[:-1], good.view(np.float32), good.reshape(64, 4), None]:
            assert not judge(records, outputs | {case: damaged}).runtime
        for change in (
            {"case": cases[1 - role]},
            {"runtime": "other"},
            {"inputUnchanged": False},
            {"outputGuardIntact": False},
            {"numericalMatch": False},
            {"execution": {}},
            {"execution": records[role]["execution"] | {"device": "another device"}},
        ):
            altered = records.copy()
            altered[role] = records[role] | change
            assert not judge(altered, outputs).runtime
    fault = good.copy()
    fault[-1] ^= 1
    assert not judge(records, {native: fault, translated: fault}).runtime
    assert judge(records, outputs | {translated: fault}).outcome == "wrong"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="requires native conformance runtimes",
)
def test_vulkan_typed_texels_require_a_valid_native_readback():
    from tests.conformance.runtimes import provision

    if not all(lowering.can_lower(language) for language in ("hlsl", "wgsl")):
        pytest.skip("needs DXC and naga")
    if not (validators.command("spirv-as") and validators.command("spirv-val")):
        pytest.skip("needs spirv-as and spirv-val")
    runtime = provision("vulkan-lavapipe")
    if not runtime.available:
        pytest.skip(runtime.reason)
    original = probes.build(LOAD, "hlsl")
    native = original.source
    wgsl = runner.translate(native, original.suffix, "wgsl", "directx")
    assert "Buffer<float4> obj : register(t4);" in native
    assert "obj: array<vec4<f32>>;" in wgsl
    assert "outp[i] = r;" in native and "outp[i] = r;" in wgsl
    other_native = native.replace("= r;", "= r.wzyx;")
    other_wgsl = wgsl.replace("= r;", "= r.wzyx;")
    changed = wgsl.replace(
        "= r;",
        "= r;\n    if (i == 57u) { outp[i].z = bitcast<f32>(bitcast<u32>(r.z) ^ 1u); }",
    )
    cases = [
        (native, wgsl),
        (native, changed),
        (native, other_wgsl),
        (native, wgsl.replace("obj[a0]", "obj[0]")),
        (native, wgsl.replace("outp[i] = r;", "if (i != 63u) { outp[i] = r; }")),
        (other_native, other_wgsl),
        (native, wgsl.replace("@binding(4)", "@binding(5)")),
        (native.replace("register(t4)", "register(t2)"), wgsl),
        (native, wgsl.replace("storage, read> obj", "storage, read_write> obj")),
        (native.replace("Buffer<float4> obj", "Buffer<float> obj"), wgsl),
    ]
    assert len(set(cases)) == len(cases)
    checked, used = execution.run(
        [replace(PAIR_LOAD, sources=pair) for pair in cases],
        runtimes="vulkan-lavapipe",
        workers=1,
    )
    assert used == ["vulkan-lavapipe"]
    same, bit, swizzle, fixed, dropped, both, moved, invalid, writable, narrow = checked
    assert (same.outcome, same.runtime) == ("supported", "vulkan-lavapipe"), same
    for bad in (bit, swizzle, fixed, dropped):
        assert (bad.outcome, bad.runtime) == ("wrong", "vulkan-lavapipe"), bad
        assert execution.DIVERGED in bad.detail
    assert "word 230" in bit.detail
    assert "word 252" in dropped.detail
    for row in (both, moved, invalid, writable, narrow):
        assert not row.runtime and row.outcome == "supported"
    assert "native Buffer.Load lane 0" in both.unrun
    assert "Translation not dispatched" in moved.unrun
    assert "storage layout at binding 4" in writable.unrun
    for row in (invalid, narrow):
        assert "uniform texel buffer at t4" in row.unrun
