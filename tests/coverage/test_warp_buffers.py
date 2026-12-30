"""Check the D3D12 request and return path for sparse byte address writes without a Windows device."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import native, runner
from tools.coverage import execution
from tools.coverage.model import Feature, Result
from tools.coverage.storage_probes import buffer_probe

STORE = """RWStructuredBuffer<uint> uin : register(u0);
RWStructuredBuffer<uint> outp : register(u1);
RWByteAddressBuffer obj : register(u8);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    obj.Store(uin[0], uin[1]);
    outp[id.x] = 0u;
}
"""


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("lost_write", [None, "native", "translated"])
def test_warp_compares_raw_storage_when_the_output_is_constant(
    monkeypatch, direction, lost_write
):
    feature = Feature("hlsl", "method", "RWByteAddressBuffer.Store", None)
    generated = STORE.replace("u8", "u2") if direction == "output" else STORE
    result = Result(feature, direction, "supported", sources=(STORE, generated))
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "validate", lambda *args, **kwargs: ([], {}))

    def dispatch(_device, jobs, _root):
        records = []
        for role, path in zip(("native", "translated"), jobs, strict=True):
            job = json.loads(path.read_text())
            register = 2 if role == "translated" and direction == "output" else 8
            assert job["bindings"] == [0, register, 1]
            assert job["resources"][1]["kind"] == "raw"
            assert not job.get("extras")
            _, files, sizes = native.d3d12_request(job, b"shader")
            assert files == ["input.bin", "input1.bin", "output.bin"]
            assert sizes[1] == 12
            folder = Path(job["directory"])
            source = np.fromfile(folder / "input.bin", dtype=np.uint32)
            target = folder / "input1.bin"
            if role != lost_write:
                words = np.fromfile(target, dtype=np.uint32)
                words[source[0] // 4] = source[1]
                words.tofile(target)
            out = folder / "output.bin"
            out.write_bytes(bytes(4) + out.read_bytes()[4:])
            records.append({"status": "executed"})
        return records

    monkeypatch.setattr(runner, "execute", dispatch)
    [judged], _ = execution.run([result], "d3d12-warp", workers=1)
    if lost_write == "native":
        assert not judged.runtime and "its native probe diverged" in judged.unrun
    elif lost_write == "translated":
        assert judged.outcome == "wrong" and "word 2" in judged.detail
        assert "byte address buffer" in judged.detail
    else:
        assert judged.outcome == "supported" and judged.runtime == "d3d12-warp"


@pytest.mark.parametrize(
    "name", ["RWStructuredBuffer.IncrementCounter", "StructuredBuffer.GetDimensions"]
)
def test_warp_keeps_its_own_structured_resource_layout(name):
    result = Result(Feature("hlsl", "method", name, None), "input", "supported")
    assert buffer_probe(result, via_spirv=True)
    direct = buffer_probe(result, via_spirv=False)
    if name.endswith("IncrementCounter"):
        assert direct.slots(False) is None
        assert direct.uav(False) == ("RWStructuredBuffer", 8)
    else:
        assert not direct
