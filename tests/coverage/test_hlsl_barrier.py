"""Direct HLSL exchanges must be safe to dispatch in the actual signed module."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import native, runner, validators
from tools.coverage import execution, hlsl_barrier, probes
from tools.coverage.model import VOID, Feature, Result, Signature

WARP = "d3d12-warp"
ALL = "AllMemoryBarrierWithGroupSync"
WAIT = "call void @dx.op.barrier(i32 80, i32 11)"
# Abridged DXC listing. The names and SSA numbers are irrelevant, but the
# two distinct structured UAVs, published words and control paths are not.
MODULE = f"""
; NumThreads=(64,1,1)
define void @main() {{
  %a = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind {{ i32 1, i32 1, i32 0, i8 1 }}, i32 1, i1 false)
  %b = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind {{ i32 0, i32 0, i32 0, i8 1 }}, i32 0, i1 false)
  %lane = call i32 @dx.op.threadId.i32(i32 93, i32 0)
  %src = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %b, %dx.types.ResourceProperties {{ i32 4108, i32 4 }})
  %read = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %src, i32 %lane, i32 0, i8 1, i32 4)
  %dst = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %a, %dx.types.ResourceProperties {{ i32 4108, i32 4 }})
  %writer = icmp eq i32 %lane, 32
  br i1 %writer, label %10, label %14
; <label>:10
  call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle %dst, i32 64, i32 0, i32 %a0, i32 undef, i32 undef, i32 undef, i8 1, i32 4)
  store i32 %a1, i32 addrspace(3)* @shared, align 4
  br label %14
; <label>:14
  {WAIT}
  %word = load i32, i32 addrspace(3)* @shared, align 4
  %other = call %dx.types.ResRet.i32 @dx.op.rawBufferLoad.i32(i32 139, %dx.types.Handle %dst, i32 64, i32 0, i8 1, i32 4)
  call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle %dst, i32 %lane, i32 0, i32 %result, i32 undef, i32 undef, i32 undef, i8 1, i32 4)
  ret void
}}
"""


def test_signed_module_requires_ordered_reads_of_the_published_words():
    def inspect(source):
        return hlsl_barrier.synchronized(source, operation=ALL, threads=64)

    assert inspect(MODULE)
    assert inspect(MODULE.replace("\n", "\r\n"))
    assert inspect(MODULE.replace("@shared", "@tile").replace("%dst", "%z"))
    assert inspect(MODULE.replace(WAIT, "")) is False
    for mode in ("3", "9", "10"):
        assert inspect(MODULE.replace(WAIT, WAIT.replace("11", mode))) is False
    split = "\n".join(WAIT.replace("11", mode) for mode in ("2", "9", "2"))
    assert inspect(MODULE.replace(WAIT, split))
    for change in (
        MODULE.replace("(64,1,1)", "(32,1,1)"),
        MODULE.replace("4108, i32 4", "4108, i32 8"),
        MODULE.replace("1, i32 1, i32 0", "1, i32 1, i32 1"),
        MODULE.replace("i32 64,", "i32 63,", 1),
        MODULE.replace("@shared", "@other", 1),
        MODULE.replace("label %14", "label %10", 1),
        MODULE.replace(WAIT, "").replace("ret void", WAIT + "\n  ret void"),
        MODULE.replace("ret void", "call void @other()\n  ret void"),
    ):
        assert change != MODULE and inspect(change) is None


def _feature(name):
    return Feature(
        "hlsl",
        "function",
        name,
        Signature(VOID, ()),
        group="intrinsics",
        crossgl="barrier" if name.startswith("Group") else name,
    )


def test_only_missing_synchronization_with_a_verified_native_exchange_is_wrong():
    result = Result(_feature(ALL), "input", "supported")
    native_record = dict(
        outcome="preserved",
        case="00000-native",
        runtime=WARP,
        dxilBarrier=True,
        execution={"status": "executed", "runtime": WARP},
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )
    withheld = dict(
        outcome="withheld", case="00000-translated", runtime=WARP, dxilBarrier=False
    )

    def judge(original, translated):
        return execution._judge(
            result, original, translated, {}, False, "", False, None, None, 0
        )

    defect = judge(native_record, withheld)
    assert defect.outcome == "wrong" and not defect.runtime
    assert execution.failure(defect.detail) == execution.LOST_BARRIER
    for change in (
        {"case": "00001-native"},
        {"runtime": "vulkan-lavapipe"},
        {"dxilBarrier": None},
        {"execution": None},
        {"inputUnchanged": False},
        {"outputGuardIntact": False},
        {"numericalMatch": False},
    ):
        checked = judge(native_record | change, withheld)
        assert checked.unrun and not checked.runtime and checked.outcome == "supported"
    for changed in (
        withheld | {"case": "00001-translated"},
        withheld | {"runtime": "vulkan-lavapipe"},
        withheld | {"dxilBarrier": None},
        withheld | {"execution": {}},
        native_record | {"case": "00000-translated", "dxilBarrier": None},
        native_record | {"case": "00000-translated", "execution": None},
    ):
        checked = judge(native_record, changed)
        assert checked.unrun and not checked.runtime and checked.outcome == "supported"


@pytest.mark.parametrize("scope", ["Group", "Device", "All"])
def test_only_synchronized_signed_modules_reach_the_d3d12_host(monkeypatch, scope):
    """Compile real DXIL and model the D3D12 wire protocol without a Windows device."""
    if not validators.tool("dxc").available:
        pytest.skip("requires DXC")
    feature = _feature(f"{scope}MemoryBarrierWithGroupSync")
    source = probes.build(feature, "hlsl").source
    call = f"{feature.name}();"
    missing = source.replace(call, "")
    other = "Device" if scope == "Group" else "Group"
    weaker = source.replace(call, f"{other}MemoryBarrierWithGroupSync();")
    sent = set()

    def execute(runtime, paths, root):
        for path in paths:
            job = json.loads(path.read_text())
            case = Path(job["artifact"]).parents[2].name
            assert case not in sent
            sent.add(case)
            binary = Path(job["binary"])
            assert validators.dxil_is_signed(binary)
            _, files, _ = native.d3d12_request(job, binary.read_bytes())
            assert job["group"] == [64, 1, 1] and job["threads"] == 64
            folder = Path(job["directory"])
            data, output = (np.fromfile(folder / f, np.uint32) for f in files)
            published = int(data[32]) + 16 * 32
            for index in range(64):
                value = int(data[index]) + 16 * index
                output[index] = value ^ published ^ 1
                if scope == "All":
                    output[index] += (published ^ 2) * 65536
            if scope != "Group":
                output[64] = published ^ (2 if scope == "All" else 1)
            if case == "00004-native":
                output[-1] ^= 1
            output.tofile(folder / files[-1])
        return [{"status": "executed", "runtime": WARP} for _ in paths]

    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = [
        Result(feature, "input", "supported", sources=pair)
        for pair in (
            (source, source),
            (source, missing),
            (source, weaker),
            (missing, source),
            (source, missing),
        )
    ]
    (good, dropped, changed, no_native, guard), _ = execution.run(
        cases, WARP, workers=1
    )
    assert good.outcome == "supported" and good.runtime == WARP
    assert sent == {
        "00000-native",
        "00000-translated",
        "00001-native",
        "00002-native",
        "00003-translated",
        "00004-native",
    }
    for row in dropped, changed:
        assert row.outcome == "wrong" and not row.runtime
        assert (
            execution.failure(row.detail) == execution.LOST_BARRIER
            and "DXIL" in row.detail
        )
    assert not no_native.runtime and "native probe did not run" in no_native.unrun
    assert not guard.runtime and "output guard" in guard.unrun
