"""Exercise the D3D12 wire layout of non-racing 64-bit and float exchanges."""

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

EXCHANGES = hlsl.parse(
    """namespace RWByteAddressBufferMethods {
void [[]] InterlockedCompareExchange64(in uint offset, in u64 compare, in u64 value, out any_int64 original);
void [[]] InterlockedExchange64(in uint offset, in any_int64 value, out any_int64 original);
void [[]] InterlockedExchangeFloat(in uint offset, in float value, out float original);
void [[]] InterlockedCompareExchangeFloatBitwise(in uint offset, in float compare, in float value, out float original);
} namespace
""",
    set(),
)


@pytest.fixture(scope="module", params=EXCHANGES, ids=lambda f: f.name)
def exchange(request):
    feature = request.param
    source = probes.build(feature, "hlsl")
    crossgl = probes.build(feature, "crossgl")
    imported = coverage.translate(source.source, source.suffix, "cgl", "directx")
    return feature, source.source, {"input": imported, "output": crossgl.source}


@pytest.fixture(scope="module", params=("input", "output"))
def row(exchange, request):
    feature, source, shaders = exchange
    generated = coverage.translate(shaders[request.param], ".cgl", "directx", "cgl")
    return Result(feature, request.param, "supported", sources=(source, generated))


def test_exchange_stores_the_original_value_in_both_shaders(row):
    name = row.feature.spelling
    last = f"a{len(row.feature.signature.params) - 1}"
    wide = name.endswith("64")
    for source in row.sources:
        assert source.count(f"obj.{name}(") == 1
        stored = source.split("outp[i] = ")[1].split(";")[0]
        assert last in stored
        if wide:
            assert "uint2" in stored and f"{last} >> 32" in stored
    assert buffer_probe(row, via_spirv=False)
    assert not buffer_probe(row)
    assert not buffer_probe(replace(row, direction=PAIR, into="wgsl"), via_spirv=False)
    assert not buffer_probe(replace(row, reference="hlsl"), via_spirv=False)


def _exchange(job, name, fault):
    """Apply the method to the exact buffer files sent to the device."""
    _, files, _ = native.d3d12_request(job, b"shader")
    folder = Path(job["directory"])
    inputs = [np.fromfile(folder / f, np.uint32) for f in files]
    offsets, raw, output = inputs[-3:]
    wide = name.endswith("64")
    width = 2 if wide else 1
    assert job["threads"] == 2
    assert job["resources"][-1]["stride"] == 4 * width
    assert job["resources"][-2]["kind"] == "raw"
    assert offsets[:2].tolist() == [4 * width, 8 * width]
    cells = raw.view(np.uint64) if wide else raw
    old = cells[1:3].copy()
    if "Compare" in name:
        compare = offsets[1:] if wide else inputs[0]
        matches = old == compare[:2]
        assert matches.tolist() == [True, False]
        value = np.where(matches, compare[1:], old)
    else:
        value = (
            inputs[0].view(np.int32).astype(np.int64).view(np.uint64)
            if wide
            else inputs[0]
        )
    cells[1:3] = value
    output[: 2 * width] = old.view(np.uint32)
    if fault == "result":
        output[2 * width - 1] ^= 1
    if fault == "storage":
        raw[width] ^= 1
    if fault == "guard":
        raw[-1] ^= 1
    raw.tofile(folder / files[-2])
    output.tofile(folder / files[-1])


@pytest.mark.parametrize(
    "fault",
    [
        "",
        "native-result",
        "native-storage",
        "native-guard",
        "translated-result",
        "translated-storage",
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
            target = 1 if row.feature.spelling == "InterlockedCompareExchange64" else 2
            receiver = (
                target + 1 if role == "translated" and row.direction == "output" else 8
            )
            assert job["bindings"] == [*range(target), receiver, target]
            assert not job.get("extras")
            _exchange(job, row.feature.spelling, fault.removeprefix(role + "-"))
        return [{"status": "executed"} for _ in jobs]

    monkeypatch.setattr(runner, "execute", dispatch)
    [judged], _ = execution.run([row], "d3d12-warp", workers=1)
    if fault.startswith("native"):
        assert not judged.runtime and "its native probe diverged" in judged.unrun
    elif fault:
        assert judged.outcome == "wrong" and judged.runtime == "d3d12-warp"
        assert "byte address buffer" in judged.detail
    else:
        assert judged.outcome == "supported" and judged.runtime == "d3d12-warp"
