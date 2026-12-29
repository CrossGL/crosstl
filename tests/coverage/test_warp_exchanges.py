"""Exercise the D3D12 wire layout of non-racing 64-bit and float atomics."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import native, runner
from tools.coverage import execution, probes
from tools.coverage import runner as coverage
from tools.coverage.features import hlsl
from tools.coverage.model import PAIR, Result
from tools.coverage.storage_probes import buffer_probe

WRITES = hlsl.parse(
    """namespace RWByteAddressBufferMethods {
void [[]] InterlockedCompareExchange64(in uint offset, in u64 compare, in u64 value, out any_int64 original);
void [[]] InterlockedExchange64(in uint offset, in any_int64 value, out any_int64 original);
void [[]] InterlockedExchangeFloat(in uint offset, in float value, out float original);
void [[]] InterlockedCompareExchangeFloatBitwise(in uint offset, in float compare, in float value, out float original);
void [[]] InterlockedCompareStore64(in uint offset, in u64 compare, in u64 value);
void [[]] InterlockedCompareStoreFloatBitwise(in uint offset, in float compare, in float value);
void [[]] InterlockedAdd64(in uint offset, in u64 value);
void [[]] InterlockedAnd64(in uint offset, in u64 value);
void [[]] InterlockedOr64(in uint offset, in u64 value);
void [[]] InterlockedXor64(in uint offset, in u64 value);
void [[]] InterlockedMin64(in uint offset, in any_int64 value);
void [[]] InterlockedMax64(in uint offset, in any_int64 value);
} namespace
""",
    set(),
)


@pytest.fixture(scope="module", params=WRITES, ids=lambda f: f.name)
def method(request):
    feature = request.param
    source = probes.build(feature, "hlsl")
    crossgl = probes.build(feature, "crossgl")
    imported = coverage.translate(source.source, source.suffix, "cgl", "directx")
    return feature, source.source, {"input": imported, "output": crossgl.source}


@pytest.fixture(scope="module", params=("input", "output"))
def row(method, request):
    feature, source, shaders = method
    generated = coverage.translate(shaders[request.param], ".cgl", "directx", "cgl")
    return Result(feature, request.param, "supported", sources=(source, generated))


def test_both_shaders_store_the_original_word_only_for_exchanges(row):
    name = row.feature.spelling
    last = f"a{len(row.feature.signature.params) - 1}"
    wide = name.endswith("64")
    for source in row.sources:
        assert source.count(f"obj.{name}(") == 1
        stored = source.split("outp[i] = ")[1].split(";")[0]
        if "Exchange" in name:
            assert last in stored
            if wide:
                assert "uint2" in stored and f"{last} >> 32" in stored
        else:
            assert stored == "0u"
    receiver = buffer_probe(row, via_spirv=False)
    assert receiver
    words = np.array([*receiver.results, 43, *receiver.after, 47], np.int32).view(
        np.uint32
    )
    assert not receiver.check_native(words[: receiver.out_count])[0]
    assert not receiver.check_native(words.astype(np.float64))[0]
    assert not buffer_probe(row)
    assert not buffer_probe(replace(row, direction=PAIR, into="wgsl"), via_spirv=False)
    assert not buffer_probe(replace(row, reference="hlsl"), via_spirv=False)


_UNSIGNED = {
    "InterlockedAdd64": np.add,
    "InterlockedAnd64": np.bitwise_and,
    "InterlockedOr64": np.bitwise_or,
    "InterlockedXor64": np.bitwise_xor,
}
_SIGNED = {"InterlockedMin64": np.minimum, "InterlockedMax64": np.maximum}


def _apply(job, name, fault):
    """Apply the method to the exact buffer files sent to the device."""
    _, files, _ = native.d3d12_request(job, b"shader")
    folder = Path(job["directory"])
    inputs = [np.fromfile(folder / f, np.uint32) for f in files]
    offsets, raw, output = inputs[-3:]
    wide = name.endswith("64")
    width = 2 if wide else 1
    assert job["threads"] == 2
    exchange = "Exchange" in name
    assert job["resources"][-1]["stride"] == (4 * width if exchange else 4)
    assert job["resources"][-2]["kind"] == "raw"
    assert offsets[:2].tolist() == [4 * width, 8 * width]
    cells = raw.view(np.uint64) if wide else raw
    old = cells[1:3].copy()
    if "Compare" in name:
        compare = offsets[1:] if wide else inputs[0]
        matches = old == compare[:2]
        assert matches.tolist() == [True, False]
        if name == "InterlockedCompareStoreFloatBitwise":
            # The two zeros compare equal as floats and unequal as bits.
            assert old.view(np.float32)[1] == compare.view(np.float32)[1] == 0
        value = np.where(matches, compare[1:], old)
    elif name in _UNSIGNED:
        value = _UNSIGNED[name](old, offsets[1:].astype(np.uint64))
    elif name in _SIGNED:
        operand = inputs[0].view(np.int32).astype(np.int64)
        value = _SIGNED[name](old.view(np.int64), operand).view(np.uint64)
        assert not np.array_equal(value, _SIGNED[name](old, operand.view(np.uint64)))
    else:
        value = (
            inputs[0].view(np.int32).astype(np.int64).view(np.uint64)
            if wide
            else inputs[0]
        )
    assert (old != value).any()
    if fault != "dropped":
        cells[1:3] = value
    returned = old.view(np.uint32) if exchange else np.zeros(2, dtype=np.uint32)
    output[: len(returned)] = returned
    if fault == "result":
        output[len(returned) - 1] ^= 1
    if fault == "storage":
        raw[width] ^= 1
    if fault == "guard":
        raw[-1] ^= 1
    if fault == "last":
        # High word of the second 64-bit destination, or the sign bit of its float.
        raw[3 * width - 1] ^= np.uint32(0x80000000)
    if fault == "short":
        raw = raw[:-1]
    raw.tofile(folder / files[-2])
    output.tofile(folder / files[-1])


@pytest.mark.parametrize(
    "fault",
    [
        "",
        "native-result",
        "native-storage",
        "native-dropped",
        "native-last",
        "native-short",
        "native-guard",
        "translated-result",
        "translated-storage",
        "translated-dropped",
        "translated-last",
        "translated-guard",
    ],
)
def test_warp_compares_previous_values_and_raw_storage(monkeypatch, row, fault):
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "validate", lambda *args, **kwargs: ([], {}))

    def dispatch(_device, jobs, _root):
        for role, path in zip(("native", "translated"), jobs, strict=True):
            job = json.loads(path.read_text())
            name = row.feature.spelling
            target = (
                1
                if name in _UNSIGNED
                or name in {"InterlockedCompareExchange64", "InterlockedCompareStore64"}
                else 2
            )
            receiver = (
                target + 1 if role == "translated" and row.direction == "output" else 8
            )
            assert job["bindings"] == [*range(target), receiver, target]
            assert not job.get("extras")
            _apply(job, name, fault.removeprefix(role + "-"))
        return [{"status": "executed"} for _ in jobs]

    monkeypatch.setattr(runner, "execute", dispatch)
    [judged], _ = execution.run([row], "d3d12-warp", workers=1)
    if fault.startswith("native"):
        assert not judged.runtime
        if fault == "native-short":
            # Truncating an input allocation fails the runner's guard check.
            assert (
                "its native probe changed an input or the output guard" in judged.unrun
            )
        else:
            assert "its native probe diverged" in judged.unrun
            assert "expected 0x" in judged.unrun
    elif fault:
        assert judged.outcome == "wrong" and judged.runtime == "d3d12-warp"
        assert "byte address buffer" in judged.detail
    else:
        assert judged.outcome == "supported" and judged.runtime == "d3d12-warp"
