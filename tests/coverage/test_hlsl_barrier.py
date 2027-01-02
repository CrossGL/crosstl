"""Direct HLSL exchanges must be safe to dispatch in the actual signed module."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import native, runner, validators
from tools.coverage import execution, hlsl_barrier, probes
from tools.coverage import runner as coverage
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type

WARP = "d3d12-warp"
ALL = "AllMemoryBarrierWithGroupSync"
WAIT = "call void @dx.op.barrier(i32 80, i32 11)"
FLAGGED = "call void @dx.op.barrierByMemoryType(i32 244, i32 3, i32 3)"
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


def test_flagged_barrier_needs_both_memory_classes_and_group_visibility():
    def inspect(source, native=True):
        return hlsl_barrier.synchronized(
            source, operation="Barrier", threads=64, native=native
        )

    source = MODULE.replace(WAIT, FLAGGED)
    assert inspect(source)
    assert inspect(MODULE) is None and inspect(MODULE, native=False)
    assert hlsl_barrier.synchronized(source, operation=ALL, threads=64) is None
    for flags in ("1, i32 3", "2, i32 3", "3, i32 1", "3, i32 2"):
        assert inspect(source.replace("3, i32 3)", f"{flags})")) is False
    for unknown in (
        source.replace(FLAGGED, "; " + FLAGGED),
        source.replace(FLAGGED, "; " + WAIT),
        source.replace("i32 244", "i32 243"),
        source.replace("3, i32 3)", "15, i32 3)"),
        source.replace(FLAGGED, FLAGGED + "\n  " + WAIT),
        source.replace(FLAGGED, "").replace("ret void", FLAGGED + "\n  ret void"),
    ):
        assert inspect(unknown, native=False) is None


def test_sync_without_visibility_still_compiles_as_signed_dxil(tmp_path):
    """Preserve the original one-lane probe separately from the two-word exchange."""
    if not validators.tool("dxc").available:
        pytest.skip("requires DXC")
    source = """RWStructuredBuffer<float> fin : register(u0);
RWStructuredBuffer<uint> outp : register(u1);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    Barrier(1u, 1u);
    outp[i] = 0u;
}
"""
    cgl = coverage.translate(source, ".hlsl", "cgl", "directx")
    imported = coverage.translate(cgl, ".cgl", "directx", "cgl")
    assert "DeviceMemoryBarrierWithGroupSync();" in imported
    original_cgl = """shader Probe {
    compute {
        layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
        buffer float* fin;
        buffer uint* outp;
        void main() {
            uint i = gl_GlobalInvocationID.x;
            Barrier(1u, 1u);
            outp[i] = 0u;
        }
    }
}
"""
    direct = coverage.translate(original_cgl, ".cgl", "directx", "cgl")
    assert "Barrier(1u, 1u);" in direct
    original_wait = "call void @dx.op.barrierByMemoryType(i32 244, i32 1, i32 1)"
    for name, shader, entry, wait in (
        ("original", source, "main", original_wait),
        ("input", imported, "CSMain", "call void @dx.op.barrier(i32 80, i32 3)"),
        ("output", direct, "CSMain", original_wait),
    ):
        path = tmp_path / f"{name}.hlsl"
        binary = path.with_suffix(".dxil")
        path.write_text(shader)
        checks, _ = validators.validate(path, "hlsl", binary, entry)
        assert all(check.status == "accepted" for check in checks), checks
        assert validators.dxil_is_signed(binary)
        assert wait in checks[-1].log


def _feature(name):
    params = (Param(Type("uint"), "const"),) * 2 if name == "Barrier" else ()
    return Feature(
        "hlsl",
        "function",
        name,
        Signature(VOID, params),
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


@pytest.mark.parametrize("scope", ["Group", "Device", "All", "Flagged"])
def test_only_synchronized_signed_modules_reach_the_d3d12_host(monkeypatch, scope):
    """Compile real DXIL and model the D3D12 wire protocol without a Windows device."""
    if not validators.tool("dxc").available:
        pytest.skip("requires DXC")
    feature = _feature(
        "Barrier" if scope == "Flagged" else f"{scope}MemoryBarrierWithGroupSync"
    )
    source = probes.build(feature, "hlsl").source
    call = "Barrier(3u, 3u);" if scope == "Flagged" else f"{feature.name}();"
    missing = source.replace(call, "")
    other = "Device" if scope == "Group" else "Group"
    weaker = source.replace(
        call,
        (
            "Barrier(3u, 1u);"
            if scope == "Flagged"
            else f"{other}MemoryBarrierWithGroupSync();"
        ),
    )
    combined = scope in ("All", "Flagged")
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
                if combined:
                    output[index] += (published ^ 2) * 65536
            if scope != "Group":
                output[64] = published ^ (2 if combined else 1)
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
