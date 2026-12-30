"""Nonzero D3D12 spaces must survive both translation and the DXIL resource table."""

import json
import struct
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conformance import native, runner
from tests.coverage.construct_grammar import construct_feature
from tools.coverage import execution, probes
from tools.coverage.model import Result


def _row(direction, change=None, role=1):
    feature = construct_feature("hlsl", "descriptor-set")
    source = probes.build(feature, "hlsl").source
    texts = [source, source.replace("main(", "CSMain(")]
    if change:
        texts[role] = texts[role].replace("b3, space1", change)
    return Result(feature, direction, "supported", sources=tuple(texts))


@pytest.fixture
def warp(monkeypatch):
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(
        runner, "validate", lambda *a, **k: ([], {"cbvs": [("cb3,space1", "1")]})
    )


def _run(monkeypatch, row, fault=None):
    scales = []

    def dispatch(_device, jobs, _root):
        for index, path in enumerate(jobs):
            job = json.loads(path.read_text())
            assert job["constants"] == {
                "slot": 3,
                "register": "b3",
                "kind": "uniform",
                "space": 1,
            }
            directory = Path(job["directory"])
            payload, _, _ = native.d3d12_request(job, b"shader")
            assert (
                struct.pack("<4I2QI", native.D3D12_CBV_SPACE, 3, 2, 0, 0, 256, 1)
                in payload
            )
            scale = struct.unpack_from(
                "<f", (directory / native.CONSTANTS).read_bytes()
            )[0]
            scales.append(scale)
            values = struct.unpack("<64f", (directory / "input.bin").read_bytes())
            assert values == tuple((i - 32) / 8 for i in range(64))
            data = struct.pack("<64f", *(v * scale for v in values))
            if fault and index == fault[0]:
                data = (
                    data[:252]
                    if fault[1] == "short"
                    else data[:252] + struct.pack("<f", 0)
                )
            out = directory / "output.bin"
            out.write_bytes(data + out.read_bytes()[256:])
        return [{"status": "executed"} for _ in jobs]

    monkeypatch.setattr(runner, "execute", dispatch)
    [result], _ = execution.run([row], "d3d12-warp", workers=1)
    return result, scales


@pytest.mark.parametrize("direction", ["input", "output"])
def test_constant_buffer_space_checks_two_payloads(warp, monkeypatch, direction):
    result, scales = _run(monkeypatch, _row(direction))
    assert scales == [2.5, 3.25, 2.5, 3.25], result
    assert result.runtime == "d3d12-warp" and result.outcome == "supported"


@pytest.mark.parametrize("fault", ["wrong", "short"])
@pytest.mark.parametrize("index", range(4))
def test_all_four_readbacks_are_required(warp, monkeypatch, index, fault):
    result, scales = _run(monkeypatch, _row("input"), (index, fault))
    assert len(scales) == 4
    if index < 2:
        assert not result.runtime and result.unrun
    else:
        assert result.runtime == "d3d12-warp" and result.outcome == "wrong"


@pytest.mark.parametrize("changed", ["b2, space1", "b3, space2", "b3", "b3, space0"])
def test_the_host_will_not_follow_a_moved_binding(warp, monkeypatch, changed):
    result, scales = _run(monkeypatch, _row("output", changed))
    assert scales == [2.5, 3.25]
    assert result.runtime == "d3d12-warp" and result.outcome == "wrong"
    result, _ = _run(monkeypatch, _row("input", changed, 0))
    assert not result.runtime and result.unrun


@pytest.mark.parametrize(
    "blocks",
    [
        [],
        [("cb3", "1")],
        [("cb3,space2", "1")],
        [("cb3,space1", "2")],
        [("cb3,space1", "1"), ("cb0", "1")],
    ],
)
def test_invalid_dxil_reflection_never_dispatches(warp, monkeypatch, blocks):
    monkeypatch.setattr(runner, "validate", lambda *a, **k: ([], {"cbvs": blocks}))
    result, scales = _run(monkeypatch, _row("input"))
    assert scales == []
    assert not result.runtime and result.unrun


def test_reflection_records_constant_buffers_before_truncating_the_log(
    monkeypatch, tmp_path
):
    from tests.conformance import validators
    from tests.conformance.process import CommandResult

    listing = (
        "; Resource Bindings:\n"
        "; Params    cbuffer  NA  NA  CB0  cb3,space1  1\r\n"
        "; Extra     cbuffer  NA  NA  CB1  cb0 1\n"
        "; outp      UAV  struct r/w U0 u1 1\n" + "a" * 6800
    )
    monkeypatch.setattr(validators, "_missing", lambda _: None)
    monkeypatch.setattr(validators, "tool", lambda _: SimpleNamespace(command=("dxc",)))
    monkeypatch.setattr(
        validators,
        "_compile_hlsl",
        lambda *a: CommandResult(("dxc",), "accepted", 0, ""),
    )
    monkeypatch.setattr(validators, "dxil_is_signed", lambda _: True)
    monkeypatch.setattr(
        validators,
        "run",
        lambda *a, **k: CommandResult(("dxc", "-dumpbin"), "accepted", 0, listing),
    )
    (_, dump), reflected = validators.validate(
        tmp_path / "in.hlsl", "hlsl", tmp_path / "out.dxil", "main"
    )
    assert "cbuffer" not in dump.log
    assert reflected["cbvs"] == [("cb3,space1", "1"), ("cb0", "1")]
