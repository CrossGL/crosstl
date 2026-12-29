"""Read the D3D12 queue, its attached counter and the returned value together."""

import json
import struct
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.conformance import native, runner
from tests.conformance.interface import InterfaceChanged, interface
from tools.coverage import execution
from tools.coverage.model import Feature, Result


@pytest.fixture(
    params=[
        "AppendStructuredBuffer.Append",
        "ConsumeStructuredBuffer.Consume",
        "RWStructuredBuffer.IncrementCounter",
        "RWStructuredBuffer.DecrementCounter",
    ]
)
def method(request):
    return request.param


def _row(name, direction):
    owner, call = name.split(".")
    dtype = "float" if call == "Consume" else "uint"
    statement = (
        "q.Append(fin[0]); outp[0] = 0u;"
        if call == "Append"
        else f"outp[0] = q.{call}();"
    )
    source = f"""RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<{dtype}> outp : register(u1);
{owner}<float> q : register(u8);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {{ {statement} }}
"""
    target = source if direction == "input" else source.replace("u8", "u2")
    return Result(
        Feature("hlsl", "method", name, None),
        direction,
        "supported",
        sources=(source, target),
    )


@pytest.fixture
def warp(monkeypatch):
    monkeypatch.delenv("CROSSTL_COVERAGE_EXECUTIONS", raising=False)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "validate", lambda *args, **kwargs: ([], {}))


def _apply(job, operation, slot, fault):
    payload, files, sizes = native.d3d12_request(job, b"shader")
    assert job["threads"] == 1 and job["group"] == [1, 1, 1]
    assert files == ["input.bin", "output.bin", "input1.bin", "input2.bin"]
    assert sizes[2:] == [12, 8]
    # The queue is the third allocation. Its extended UAV view names
    # allocation four (one-based) as its counter, without binding u3.
    view = struct.unpack_from("<4I2Q8I", payload, len(payload) - 64)
    assert view[:6] == (native.D3D12_UAV | 8, slot, 2, 4, 0, 12)
    assert view[6:] == (0,) * 6 + (4, 0)
    directory = Path(job["directory"])
    # Apply the operation to the bytes in the request, including both supplied
    # allocations. The default initial contents for extra resources differ.
    assert struct.unpack_from("<II", payload) == (native.D3D12_REQUEST, 4)
    data, pos = [], 8
    for name, size in zip(files, sizes, strict=True):
        assert struct.unpack_from("<Q", payload, pos) == (size,)
        data.append(bytearray(payload[pos + 8 : pos + 8 + size]))
        assert data[-1] == (directory / name).read_bytes()
        pos += 8 + size
    source, output, queue, counter = data
    start, guard = struct.unpack("<2I", counter)
    assert guard == 43
    assert struct.unpack("<3f", queue) == (4.25, -0.5, 3.0)
    advances = operation in {"Append", "IncrementCounter"}
    assert start == (1 if advances else 2)
    index = start if advances else start - 1
    if operation == "Append":
        if fault != "element":
            queue[4 * index : 4 * (index + 1)] = source[:4]
        output[:4] = bytes(4)
    elif operation == "Consume":
        output[:4] = queue[4 * index : 4 * (index + 1)]
    else:
        output[:4] = struct.pack("<I", index)
    if fault != "inactive":
        counter[:] = struct.pack("<2I", start + (1 if advances else -1), guard)
    if fault == "count-guard":
        counter[-1] ^= 1
    if fault == "queue-guard":
        queue[-1] ^= 1
    if fault == "element" and operation != "Append":
        queue[4] ^= 1
    if fault == "left":
        queue[0] ^= 1
    if fault == "output":
        output[0] ^= 1
    if fault == "truncated":
        del counter[4:]
    for name, contents in zip(files, data, strict=True):
        (directory / name).write_bytes(contents)


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "fault",
    [
        "",
        "inactive",
        "queue-guard",
        "count-guard",
        "element",
        "left",
        "output",
        "truncated",
    ],
)
def test_queue_and_attached_counter_are_both_observed(
    monkeypatch, warp, method, direction, fault
):
    row = _row(method, direction)

    def run(change):
        def dispatch(_device, jobs, _root):
            for role, path in zip(("native", "translated"), jobs, strict=True):
                slot = 2 if role == "translated" and direction == "output" else 8
                _apply(
                    json.loads(path.read_text()),
                    method.split(".")[-1],
                    slot,
                    fault if role == change else "",
                )
            return [{"status": "executed"} for _ in jobs]

        monkeypatch.setattr(runner, "execute", dispatch)
        [result], _ = execution.run([row], "d3d12-warp", workers=1)
        return result

    judged = run("translated")
    assert judged.runtime == "d3d12-warp"
    if fault:
        assert judged.outcome == "wrong"
        bad_reference = run("native")
        assert not bad_reference.runtime and "its native probe" in bad_reference.unrun
        if fault != "truncated":
            assert "expected 0x" in bad_reference.unrun
    else:
        assert judged.outcome == "supported"


@pytest.mark.parametrize(
    "old,new",
    [
        ("register(u8)", "register(u7)"),
        ("register(u8)", "register(u8, space1)"),
        ("float> q", "float2> q"),
        ("AppendStructuredBuffer", "RWStructuredBuffer"),
        ("q :", "q[1] :"),
        ("uint> outp", "int> outp"),
        ("1, 1, 1", "2, 1, 1"),
    ],
)
def test_queue_binding_is_not_guessed_from_a_different_interface(tmp_path, old, new):
    source = _row("AppendStructuredBuffer.Append", "input").sources[0]
    assert old in source
    artifact = tmp_path / "probe.hlsl"
    artifact.write_text(source.replace(old, new))
    with pytest.raises(InterfaceChanged):
        interface(
            artifact,
            "hlsl",
            1,
            input_count=3,
            d3d12_queue=("AppendStructuredBuffer", 8),
        )


@pytest.mark.parametrize("role", ["native", "translated"])
def test_moved_counter_needs_a_working_reference(monkeypatch, warp, role):
    row = _row("RWStructuredBuffer.DecrementCounter", "output")
    source, target = row.sources
    if role == "native":
        source = source.replace("u8", "u7")
    else:
        target = target.replace("u2", "u7")

    def dispatch(_device, jobs, _root):
        [path] = jobs
        slot = 2 if role == "native" else 8
        _apply(json.loads(path.read_text()), "DecrementCounter", slot, "")
        return [{"status": "executed"}]

    monkeypatch.setattr(runner, "execute", dispatch)
    [outcome], _ = execution.run(
        [replace(row, sources=(source, target))], "d3d12-warp", workers=1
    )
    if role == "native":
        assert not outcome.runtime and "its native probe" in outcome.unrun
    else:
        assert outcome.runtime == "d3d12-warp" and outcome.outcome == "wrong"
        assert "at u2" in outcome.detail


@pytest.mark.parametrize(
    "filename,contents",
    [
        ("input1.bin", bytes(8)),
        ("input2.bin", struct.pack("<I", 1)),
        ("input2.bin", struct.pack("<2I", 0, 43)),
        ("input2.bin", struct.pack("<2I", 3, 43)),
    ],
)
def test_queue_cannot_dispatch_without_both_guards(
    monkeypatch, warp, filename, contents
):
    def dispatch(_device, jobs, _root):
        for path in jobs:
            job = json.loads(path.read_text())
            (path.parent / filename).write_bytes(contents)
            with pytest.raises(RuntimeError, match="guarded counter"):
                native.d3d12_request(job, b"shader")
        return [{"status": "harness-error"} for _ in jobs]

    monkeypatch.setattr(runner, "execute", dispatch)
    row = _row("RWStructuredBuffer.IncrementCounter", "input")
    [outcome], _ = execution.run([row], "d3d12-warp", workers=1)
    assert not outcome.runtime and "harness-error" in outcome.unrun


def test_wrong_reflected_queue_stride_does_not_count_as_a_run(monkeypatch, warp):
    monkeypatch.setattr(
        runner, "validate", lambda *_args, **_kwargs: ([], {"strides": {"q": 8}})
    )
    monkeypatch.setattr(
        runner, "execute", lambda *_: pytest.fail("unexpected dispatch")
    )
    row = _row("AppendStructuredBuffer.Append", "input")
    [outcome], _ = execution.run([row], "d3d12-warp", workers=1)
    assert not outcome.runtime and "four-byte HLSL queue" in outcome.unrun
