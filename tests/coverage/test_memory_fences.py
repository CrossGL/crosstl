"""A single silent zero store does not prove that the memory operation survived."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, hlsl_barrier, lowering, memory_fences, probes
from tools.coverage.model import VOID, Feature, Result, Signature

VULKAN = "vulkan-lavapipe"
WARP = "d3d12-warp"
DEVICE = "DeviceMemoryBarrier"
GROUP = "GroupMemoryBarrier"
ALL = "AllMemoryBarrier"
HLSL = Feature(
    "hlsl",
    "function",
    ALL,
    Signature(VOID, ()),
    group="intrinsics",
    crossgl="memoryBarrier",
)
SLANG = replace(HLSL, language="slang", group="hlsl")

# The straight-line store of a zero marker in a Slang module. A debug string
# and a helper deliberately carry a fence that cannot order the entry's store.
SPIRV = """
OpEntryPoint GLCompute %main "main" %id %output
OpExecutionMode %main LocalSize 1 1 1
%debug = OpString "not code
OpMemoryBarrier %device %all
"
OpDecorate %id BuiltIn GlobalInvocationId
OpDecorate %output DescriptorSet 0
OpDecorate %output Binding 1
%uint = OpTypeInt 32 0
%zero = OpConstant %uint 0
%device = OpConstant %uint 1
%group = OpConstant %uint 2
%shared = OpConstant %uint 264
%storage = OpConstant %uint 2120
%all = OpConstant %uint 2376
%other = OpFunction %void None %fn
%unused = OpLabel
OpMemoryBarrier %device %all
OpReturn
OpFunctionEnd
%main = OpFunction %void None %fn
%bb = OpLabel
%xyz = OpLoad %v3uint %id
%lane = OpCompositeExtract %uint %xyz 0
; OpMemoryBarrier %device %all
{fences}
%dst = OpAccessChain %ptr %output %zero %lane
OpStore %dst %zero
OpReturn
OpFunctionEnd
"""
DXIL = """
; NumThreads=(1,1,1)
define void @CSMain() {{
  %o = call %dx.types.Handle @dx.op.createHandleFromBinding(i32 217, %dx.types.ResBind {{ i32 1, i32 1, i32 0, i8 1 }}, i32 1, i1 false)
  %x = call i32 @dx.op.threadId.i32(i32 93, i32 0)
  %v = call %dx.types.Handle @dx.op.annotateHandle(i32 216, %dx.types.Handle %o, %dx.types.ResourceProperties {{ i32 4108, i32 4 }})
  ; call void @dx.op.barrier(i32 80, i32 10)
  {fences}
  call void @dx.op.rawBufferStore.i32(i32 140, %dx.types.Handle %v, i32 %x, i32 0, i32 0, i32 undef, i32 undef, i32 undef, i8 1, i32 4)
  ret void
}}
"""
WAIT = "call void @dx.op.barrier(i32 80, i32 {})"
BUFFER = "OpMemoryBarrier %device %storage"
SHARED = "OpMemoryBarrier %group %shared"
BOTH = "OpMemoryBarrier %device %all"


@pytest.mark.parametrize(
    "operation,instruction,mode",
    [(DEVICE, BUFFER, 2), (GROUP, SHARED, 8), (ALL, BOTH, 10)],
)
def test_only_the_translation_may_strengthen_the_requested_memory_classes(
    operation, instruction, mode
):
    def check(ops, modes, wanted, *, native=False):
        spirv = SPIRV.format(fences="\n".join(ops))
        dxil = DXIL.format(fences="\n".join(WAIT.format(m) for m in modes))
        assert memory_fences.spirv(spirv, operation, native=native) is wanted
        assert hlsl_barrier.ordered(dxil, operation=operation, native=native) is wanted

    for native in (False, True):
        check([], [], False, native=native)
        for op, bit in ((SHARED, 8), (BUFFER, 2), (BOTH, 10)):
            expected = mode == bit if native else bit & mode == mode
            check([op], [bit], expected, native=native)
        check([BUFFER, SHARED], [2, 8], not native, native=native)
        sync = instruction.replace("OpMemoryBarrier", "OpControlBarrier %group")
        check([sync], [mode | 1], not native, native=native)
    # Restricting the device memory fence to the current workgroup loses its scope.
    check(["OpMemoryBarrier %group %storage"], [4], False)
    check(["OpControlBarrier %group %group %zero"], [1], False)


def test_storage_ordering_requires_the_full_scope_and_both_directions():
    def ordered(*semantics):
        instructions = []
        for value in semantics:
            instructions.append(f"%sem{value} = OpConstant %uint {value}")
            instructions.append(f"OpMemoryBarrier %device %sem{value}")
        return memory_fences.spirv(
            SPIRV.format(fences="\n".join(instructions)), DEVICE, native=False
        )

    uav = 0x40 | 0x800
    assert ordered(uav | 8) is True
    assert ordered(0x40 | 8, 0x800 | 8) is True
    assert ordered(0x40 | 8) is False
    assert ordered(0x800 | 8) is False
    assert ordered(uav | 2) is False
    assert ordered(uav | 4) is False
    assert ordered(uav | 2, uav | 4) is None


def test_ordering_must_precede_the_unique_store_to_the_expected_lane():
    ordered = SPIRV.format(fences=BOTH)
    dxil = DXIL.format(fences=WAIT.format(10))
    late = SPIRV.format(fences="").replace(
        "OpStore %dst %zero", f"OpStore %dst %zero\n{BOTH}"
    )
    assert memory_fences.spirv(late, ALL, native=False) is False
    assert (
        hlsl_barrier.ordered(
            DXIL.format(fences="").replace("ret void", WAIT.format(10) + "\nret void"),
            operation=ALL,
            native=False,
        )
        is False
    )
    for original, changed in (
        ("GLCompute", "Fragment"),
        ("1 1 1", "64 1 1"),
        ("Binding 1", "Binding 2"),
        ("DescriptorSet 0", "DescriptorSet 1"),
        ("OpStore %dst %zero", "OpStore %dst %zero\nOpStore %dst %zero"),
        ("%output %zero %lane", "%output %zero %zero"),
        ("%xyz 0", "%xyz 1"),
        ("%bb = OpLabel", "%bb = OpLabel\nOpBranch %join\n%join = OpLabel"),
        ("%all = OpConstant", "%all = OpSpecConstant"),
        ("OpStore %dst %zero", "OpCopyMemory %dst %other\nOpStore %dst %zero"),
    ):
        assert (
            memory_fences.spirv(ordered.replace(original, changed), ALL, native=False)
            is None
        )
    for original, changed in (
        ("(1,1,1)", "(32,1,1)"),
        ("i32 %x, i32 0", "i32 0, i32 0"),
        ("4108, i32 4", "4108, i32 8"),
        ("ret void", "call void @extra()\nret void"),
    ):
        assert (
            hlsl_barrier.ordered(
                dxil.replace(original, changed), operation=ALL, native=False
            )
            is None
        )


def test_direct_probes_only():
    for feature in (HLSL, SLANG):
        row = Result(feature, "input", "supported")
        assert memory_fences.applies(row)
        assert memory_fences.applies(replace(row, direction="output"))
        assert not memory_fences.applies(replace(row, into="wgsl", direction="pair"))
        assert not memory_fences.applies(replace(row, reference=True))
        for bad in (
            replace(feature, stage="fragment"),
            replace(feature, crossgl="barrier"),
            replace(feature, group="other"),
        ):
            assert not memory_fences.applies(replace(row, feature=bad))


@pytest.mark.parametrize(
    "host,feature", [(WARP, HLSL), (VULKAN, HLSL), (VULKAN, SLANG)]
)
def test_withholding_requires_an_independent_readback_on_the_same_host(host, feature):
    native = dict(
        outcome="preserved",
        case="00000-native",
        runtime=host,
        execution={"status": "executed", "runtime": host},
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )
    withheld = None
    via = host == VULKAN
    if not via:
        native["dxilBarrier"] = True
        withheld = dict(
            outcome="withheld", case="00000-translated", runtime=WARP, dxilBarrier=False
        )

    def judge(source, target):
        return execution._judge(
            Result(feature, "output", "supported"),
            source,
            target,
            {},
            False,
            execution.LOST_FENCE if via else "",
            via,
            None,
            None,
            0,
        )

    wrong = judge(native, withheld)
    assert wrong.outcome == "wrong" and not wrong.runtime
    assert wrong.withheld == host
    assert execution.failure(wrong.detail) == execution.LOST_FENCE
    assert ("SPIR-V" if via else "DXIL") in wrong.detail
    for change in (
        {"case": "00001-native"},
        {"runtime": "other"},
        {"execution": None},
        {"inputUnchanged": False},
        {"numericalMatch": False},
        {"outputGuardIntact": False},
    ):
        unmeasured = judge(native | change, withheld)
        assert (
            unmeasured.outcome == "supported"
            and unmeasured.unrun
            and not unmeasured.runtime
        )
    if withheld:
        assert judge(native | {"dxilBarrier": None}, withheld).unrun
        for bad in (
            {"case": "00001-translated"},
            {"runtime": VULKAN},
            {"execution": {}},
            {"dxilBarrier": None},
        ):
            assert judge(native, withheld | bad).unrun
    else:
        assert judge(native, native | {"case": "00000-translated"}).unrun


@pytest.mark.parametrize("feature", [HLSL, SLANG], ids=["hlsl", "slang"])
def test_lavapipe_exercises_the_original_zero_markers(monkeypatch, feature):
    from tests.conformance import runtimes

    if (
        not lowering.can_lower(feature.language)
        or not runtimes.provision(runtimes.RUNTIMES[VULKAN]).available
    ):
        pytest.skip("requires the SPIR-V compiler and lavapipe")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    source = probes.build(feature, feature.language).source
    call = f"{ALL}();"
    weaker = source.replace(call, f"{GROUP}();")
    dropped = source.replace(call, "")
    split = source.replace(call, f"{GROUP}(); {DEVICE}();")
    wrong = source.replace("outp[i] = 0u;", "outp[i] = 1u;")
    assert len({source, weaker, dropped, split, wrong}) == 5
    rows = [
        Result(feature, "input", "supported", sources=pair)
        for pair in (
            (source, source),
            (source, split),
            (weaker, source),
            (source, weaker),
            (source, dropped),
            (source, wrong),
            (wrong, dropped),
        )
    ]
    (original, stronger, reference, partial, absent, word, guard), _ = execution.run(
        rows, VULKAN, workers=1
    )
    for checked in (original, stronger):
        assert checked.outcome == "supported" and checked.runtime == VULKAN
    assert (
        "its native probe lacks verified AllMemoryBarrier" in reference.unrun
        and not reference.runtime
    )
    for faulty in (partial, absent):
        assert faulty.outcome == "wrong" and not faulty.runtime
        assert execution.failure(faulty.detail) == execution.LOST_FENCE
    assert (
        word.runtime == VULKAN and execution.failure(word.detail) == execution.DIVERGED
    )
    assert not guard.runtime and "native probe diverged" in guard.unrun


def test_signed_dxil_gate_checks_only_the_module_to_be_dispatched(monkeypatch):
    """Exercise the DXC/host wire contract with a test double for WARP."""
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from tests.conformance import native, runner, validators

    if not validators.tool("dxc").available:
        pytest.skip("requires DXC")
    sent = set()

    def execute(runtime, paths, root):
        for path in paths:
            job = json.loads(path.read_text())
            binary = Path(job["binary"])
            assert validators.dxil_is_signed(binary)
            _, files, _ = native.d3d12_request(job, binary.read_bytes())
            assert job["group"] == [1, 1, 1] and job["threads"] == 64
            case = Path(job["artifact"]).parents[2].name
            sent.add(case)
            output = Path(job["directory"]) / files[-1]
            words = np.fromfile(output, np.uint32)
            words[:64] = 0
            if case == "00005-native":
                words[63] = 1
            words.tofile(output)
        return [{"status": "executed", "runtime": WARP} for _ in paths]

    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "execute", execute)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    source = probes.build(HLSL, "hlsl").source
    call = f"{ALL}();"
    missing = source.replace(call, "")
    weakened = source.replace(call, f"{DEVICE}();")
    split = source.replace(call, f"{DEVICE}(); {GROUP}();")
    rows = [
        Result(HLSL, "output", "supported", sources=pair)
        for pair in (
            (source, source),
            (source, split),
            (source, missing),
            (source, weakened),
            (missing, source),
            (source, missing),
        )
    ]
    (good, equivalent, lost, weak, bad, marker), _ = execution.run(
        rows, WARP, workers=1
    )
    assert good.runtime == equivalent.runtime == WARP
    assert good.outcome == equivalent.outcome == "supported"
    assert sent == {
        "00000-native",
        "00000-translated",
        "00001-native",
        "00001-translated",
        "00002-native",
        "00003-native",
        "00004-translated",
        "00005-native",
    }
    for faulty in (lost, weak):
        assert (
            not faulty.runtime
            and execution.failure(faulty.detail) == execution.LOST_FENCE
        )
    assert (
        not bad.runtime
        and "its native probe lacks verified AllMemoryBarrier" in bad.unrun
    )
    assert "native probe diverged" in marker.unrun and not marker.runtime
