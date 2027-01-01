"""A synchronizing barrier must publish a different invocation's word."""

import re
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import (
    execution,
    lanes,
    lowering,
    probes,
    semantic,
    spirv_input,
    validators,
    workgroup_barrier,
)
from tools.coverage.model import VOID, Feature, Param, Result, Signature, Type

BARRIER = Feature(
    "wgsl",
    "function",
    "workgroupBarrier",
    Signature(VOID, ()),
    group="barriers",
    crossgl="barrier",
)
SLANG = replace(
    BARRIER, language="slang", name="GroupMemoryBarrierWithGroupSync", group="hlsl"
)
DEVICE = replace(
    SLANG,
    name="DeviceMemoryBarrierWithGroupSync",
    crossgl="DeviceMemoryBarrierWithGroupSync",
)
STORAGE = replace(BARRIER, name="storageBarrier", crossgl="memoryBarrierBuffer")
COMBINED = replace(
    SLANG, name="AllMemoryBarrierWithGroupSync", crossgl="AllMemoryBarrierWithGroupSync"
)
HLSL_GROUP, HLSL_DEVICE, HLSL_COMBINED = (
    replace(feature, language="hlsl", group="intrinsics")
    for feature in (SLANG, DEVICE, COMBINED)
)
FLAGGED = replace(
    HLSL_COMBINED,
    name="Barrier",
    crossgl="Barrier",
    signature=Signature(VOID, (Param(Type("uint"), "const"),) * 2),
)
BOTH = (COMBINED, HLSL_COMBINED, FLAGGED)
PUBLISH_BUFFER = (STORAGE, DEVICE, HLSL_DEVICE, *BOTH)
CONTROL = replace(
    BARRIER,
    language="spirv",
    name="OpControlBarrier",
    spelling="barrier",
    group="core-barrier",
)
HOST = "vulkan-lavapipe"
barriers = pytest.mark.parametrize(
    "barrier",
    [BARRIER, SLANG, HLSL_GROUP, *PUBLISH_BUFFER],
    ids=[
        "wgsl",
        "slang",
        "hlsl",
        "wgsl-storage",
        "slang-storage",
        "hlsl-storage",
        "slang-combined",
        "hlsl-combined",
        "hlsl-flags",
    ],
)


@barriers
@pytest.mark.parametrize("native", [True, False])
def test_workgroup_publish_and_baseline_have_the_same_bindings(barrier, native):
    language = barrier.language if native else "crossgl"
    call = barrier.name if native else barrier.crossgl
    assert lanes.cooperative(barrier) and not lanes.divergent(barrier)
    probe = probes.build(barrier, language)
    base = probes.build(barrier, language, baseline=True)
    assert probe.reads == base.reads == ("uint", f"-> {Type('uint')!r}")
    for source in (probe.source, base.source):
        assert execution.input_buffers(source) == ("uin",)
        assert f"if (i == {execution.THREADS // 2}u)" in source
        assert "uin[i + 0u] + i * 16u" in source
    args = "3u, 3u" if barrier == FLAGGED else ""
    write, read = probe.source.split(f"{call}({args});")
    assert f"{call}(" not in base.source
    if barrier in BOTH:
        assert "tile = value ^ 1u;" in write and "outp[64u] = value ^ 2u;" in write
        assert "tile ^ (outp[64u] << 16u) ^ value" in read
        assert "uin[0u] << 16u" in base.source
        return
    cell = f"outp[{execution.THREADS}u]" if barrier in PUBLISH_BUFFER else "tile"
    assert f"{cell} = value ^ 1u;" in write and f"outp[i] = {cell} ^ value;" in read
    if barrier in PUBLISH_BUFFER:
        assert "tile" not in probe.source and f"= {cell}" not in base.source
    assert "outp[i] = value ^ 1u;" in base.source


def test_other_fences_and_signatures_do_not_exchange_workgroup_words():
    for other in (
        replace(HLSL_GROUP, name="GroupMemoryBarrier"),
        replace(HLSL_DEVICE, name="DeviceMemoryBarrier"),
        replace(HLSL_COMBINED, name="AllMemoryBarrier"),
        replace(HLSL_GROUP, crossgl="memoryBarrierShared"),
        replace(FLAGGED, language="slang"),
        replace(FLAGGED, group="other"),
        replace(FLAGGED, signature=Signature(VOID, ())),
        replace(FLAGGED, signature=Signature(VOID, (Param(Type("uint")),) * 2)),
        replace(FLAGGED, crossgl=COMBINED.name),
        replace(CONTROL, name="OpMemoryBarrier"),
        replace(CONTROL, group="other"),
        replace(CONTROL, spelling="memoryBarrier"),
        replace(CONTROL, crossgl="memoryBarrierShared"),
        replace(BARRIER, name="storageBarrier"),
        replace(STORAGE, name="textureBarrier", crossgl="memoryBarrierImage"),
        replace(STORAGE, crossgl="memoryBarrierShared"),
        replace(STORAGE, language="slang"),
        replace(BARRIER, language="slang"),
        replace(SLANG, language="wgsl"),
        replace(SLANG, language="hlsl"),
        replace(SLANG, name="GroupMemoryBarrier"),
        replace(SLANG, name="DeviceMemoryBarrierWithGroupSync"),
        replace(DEVICE, language="hlsl"),
        replace(DEVICE, name="DeviceMemoryBarrier"),
        replace(COMBINED, language="hlsl"),
        replace(COMBINED, name="AllMemoryBarrier"),
        replace(COMBINED, crossgl="barrier"),
        replace(BARRIER, name="textureBarrier"),
        replace(BARRIER, language="glsl"),
        replace(BARRIER, category="method"),
        replace(BARRIER, stage="fragment"),
        replace(BARRIER, signature=Signature(VOID, (Param(Type("uint")),))),
        replace(BARRIER, counterpart=BARRIER.signature),
        replace(BARRIER, crossgl="memoryBarrierBuffer"),
        replace(BARRIER, spelling="alternate"),
        replace(BARRIER, extension="other"),
        replace(BARRIER, target="other"),
    ):
        assert not lanes.checked_group_barrier(other)


def test_control_barrier_uses_the_same_live_glsl_and_crossgl_exchange(monkeypatch):
    assert lanes.cooperative(CONTROL) and not lanes.divergent(CONTROL)

    def lower(feature, language, uniforms):
        assert language == "glsl"
        glsl = probes.build(feature, language)
        crossgl = probes.build(CONTROL, "crossgl")
        assert glsl.reads == crossgl.reads
        for probe in (glsl, crossgl):
            assert execution.input_buffers(probe.source) == ("uin",)
            write, read = probe.source.split("barrier();")
            assert "tile = value ^ 1u;" in write
            assert "outp[i] = tile ^ value;" in read
        return (
            "%f = OpFunction %void None %fn\nOpControlBarrier %g %g %order\nOpFunctionEnd",
            glsl,
        )

    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(spirv_input, "_lowered", lower)
    assert "OpControlBarrier" in spirv_input.build(CONTROL).source


def test_lavapipe_withholds_a_weakened_spirv_control_barrier(monkeypatch):
    from tests.conformance import runner as host
    from tests.conformance import runtimes
    from tools.coverage import runner

    if not (lowering.can_lower("glsl") and validators.available("spirv")):
        pytest.skip("requires glslang and SPIRV-Tools")
    if not runtimes.provision(runtimes.RUNTIMES[HOST]).available:
        pytest.skip("requires lavapipe")
    good = runner.run(
        [(CONTROL, direction, "spirv") for direction in ("input", "output")], workers=1
    )
    cases = list(good)
    for r in good:
        assert r.sources, r
        native, translated = r.sources
        assert semantic.instructions(native)["OpControlBarrier(2,2,264)"] == 1
        # The opcode still exists, with storage-only memory semantics.
        weak = re.sub(r"(OpConstant %\S+ )264\b", r"\g<1>72", translated)
        assert validators.validate("spirv", weak).accepted
        assert semantic.instructions(weak)["OpControlBarrier(2,2,72)"] == 1
        cases.append(replace(r, sources=(native, weak)))
    weakened = cases[2].sources[1]
    cases.append(replace(good[0], sources=(weakened, good[0].sources[1])))
    stock = host.run_suite
    seen = set()

    def guarded(batch, *args, **kwargs):
        seen.update(c.id for c in batch)
        assert not seen & {
            "00002-translated",
            "00003-translated",
            "00004-native",
            "00004-translated",
        }
        return stock(batch, *args, **kwargs)

    monkeypatch.setattr(host, "run_suite", guarded)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    results, _ = execution.run(cases, HOST, workers=1)
    for verified in results[:2]:
        assert verified.outcome == "supported" and verified.runtime == HOST, verified
    for failed in results[2:4]:
        assert failed.outcome == "wrong" and not failed.runtime
        assert execution.failure(failed.detail) == execution.LOST_BARRIER
    assert not results[4].runtime and "native probe did not run" in results[4].unrun


def _require_compiler(barrier):
    if not lowering.can_lower(barrier.language):
        pytest.skip(f"{barrier.language} compiler or spirv-dis unavailable")


@barriers
def test_exchange_keeps_the_barrier_semantic_id(barrier):
    _require_compiler(barrier)
    operands = {
        STORAGE.name: "2,1,72",
        DEVICE.name: "2,1,2120",
        COMBINED.name: "2,1,2376",
        FLAGGED.name: "2,2,328",
    }.get(barrier.name, "2,2,264")
    assert semantic.lower(barrier) == (f"OpControlBarrier({operands})", "")


def test_hlsl_flagged_exchange_checks_both_translations_and_both_payloads(monkeypatch):
    from tests.conformance import runtimes
    from tools.coverage import runner

    _require_compiler(FLAGGED)
    if not runtimes.provision(runtimes.RUNTIMES[HOST]).available:
        pytest.skip("requires lavapipe")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    rows = [build(FLAGGED, "hlsl") for build in (runner.run_input, runner.run_output)]
    changed = []
    for row, wait, tag in zip(
        rows, ("AllMemoryBarrierWithGroupSync()", "Barrier(3u, 3u)"), (1, 2)
    ):
        assert row.sources, row
        source, translated = row.sources
        assert "Barrier(3u, 3u);" in source and wait in translated
        corrupt = translated.replace(f"value ^ {tag}u", "value ^ 4u")
        assert corrupt != translated
        changed.append(replace(row, sources=(source, corrupt)))
    results, _ = execution.run(rows + changed, HOST, workers=1)
    for result in results[:2]:
        assert result.outcome == "supported" and result.runtime == HOST, result
    for wrong in results[2:]:
        assert wrong.outcome == "wrong" and wrong.runtime == HOST
        assert execution.failure(wrong.detail) == execution.DIVERGED


@barriers
def test_every_lane_and_padding_word_are_checked(tmp_path, barrier):
    data = (execution.inputs("uin"),)
    n = execution.THREADS
    ref = workgroup_barrier.reference(
        barrier.name, ("uin",), data, n, execution.WORDS, execution._UNWRITTEN
    )
    assert ref[1] == barrier.name
    path = tmp_path / "probe.spvasm"
    path.write_text(
        _STORAGE if barrier in PUBLISH_BUFFER else _EXCHANGE, encoding="utf-8"
    )
    case = execution._case(
        "00000-native",
        path,
        "spirv",
        data,
        None,
        {},
        n,
        word_reference=ref,
    )
    actual = np.full(n * execution.WORDS, execution._UNWRITTEN, np.uint32)
    inputs = [int(data[0][i]) + 16 * i for i in range(n)]
    for i in range(n):
        actual[i] = inputs[i] ^ inputs[n // 2] ^ 1
        if barrier in BOTH:
            actual[i] += (inputs[n // 2] ^ 2) * 65536
    if barrier in PUBLISH_BUFFER:
        actual[n] = inputs[n // 2] ^ (2 if barrier in BOTH else 1)
        assert (
            workgroup_barrier.reference(barrier.name, ("uin",), data, n, 1, 0) is None
        )
    assert case.check(data, actual)[0]
    if barrier in BOTH:
        changed = actual.copy()
        changed[n - 1] ^= 1 << 16
        assert not case.check(data, changed)[0]
    for index in (0, n // 2, n - 1, n, n + 1, len(actual) - 1):
        changed = actual.copy()
        changed[index] ^= 1
        ok, error = case.check(data, changed)
        assert not ok and f"at word {index}," in error["reason"]
    assert not case.check(data, actual[:-1])[0]
    assert not case.check(data, actual.view(np.float32))[0]
    for names, buffers in (
        (("iin",), data),
        (("uin",), (data[0][: n - 1],)),
        (("uin",), (data[0].astype(np.int32),)),
        (("uin",), (data[0] + 16,)),
    ):
        assert (
            workgroup_barrier.reference(
                barrier.name, names, buffers, n, execution.WORDS, execution._UNWRITTEN
            )
            is None
        )


_SYNC = "OpControlBarrier %group %group %order"
_EXCHANGE = """
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 64 1 1
%word = OpTypeInt 32 0
%pointer = OpTypePointer Workgroup %word
%tile = OpVariable %pointer Workgroup
%group = OpConstant %word 2
%order = OpConstant %word 264
OpStore %tile %zero
OpControlBarrier %group %group %order
OpStore %tile %value
OpBranch %merge
%other = OpLabel
OpBranch %merge
%merge = OpLabel
OpControlBarrier %group %group %order
%read = OpLoad %word %tile
"""


def test_only_a_barrier_between_the_writer_and_reader_proves_the_exchange():
    def ordered(assembly):
        return workgroup_barrier.synchronized(
            assembly, execution._spirv_buffers(assembly)[0], 64, operation=BARRIER.name
        )

    assert ordered(_EXCHANGE)
    before, _, after = _EXCHANGE.rpartition(_SYNC)
    assert _SYNC in before  # A compiler-generated initialization barrier
    assert ordered(before + after) is False
    assert ordered(before + "; " + _SYNC + after) is False
    fence = "OpMemoryBarrier %group %order\n"
    assert ordered(before + fence + after) is False
    assert ordered(before + fence + _SYNC + "\n" + fence + after) is None
    assert ordered(_EXCHANGE.replace("%tile", "%3").replace("264", "328"))
    # A storage-only fence is not a workgroup memory barrier.
    assert ordered(_EXCHANGE.replace("264", "72")) is False
    for changed in (
        _EXCHANGE.replace("LocalSize 64", "LocalSize 1"),
        _EXCHANGE.replace("GLCompute", "Fragment"),
        _EXCHANGE.replace("264", "256"),
        _EXCHANGE.replace("word 2\n", "word 3\n"),
        _EXCHANGE.replace("OpTypeInt 32", "OpTypeInt 16"),
        _EXCHANGE.replace("%read = OpLoad", "%read = OpCopyObject"),
        _EXCHANGE.replace("OpBranch %merge", "OpBranch %else"),
        before + "%r = OpFunctionCall %void %fn" + after,
    ):
        assert ordered(changed) is None


_STORAGE = """
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %output DescriptorSet 0
OpDecorate %output Binding 1
OpDecorate %array ArrayStride 4
OpDecorate %block Block
OpMemberDecorate %block 0 Offset 0
%word = OpTypeInt 32 0
%array = OpTypeRuntimeArray %word
%block = OpTypeStruct %array
%block_ptr = OpTypePointer StorageBuffer %block
%array_ptr = OpTypePointer StorageBuffer %array
%word_ptr = OpTypePointer StorageBuffer %word
%output = OpVariable %block_ptr StorageBuffer
%zero = OpConstant %word 0
%group = OpConstant %word 2
%device = OpConstant %word 1
%order = OpConstant %word 72
%slot = OpConstant %word 64
%out = OpAccessChain %array_ptr %output %zero
%writer = OpAccessChain %word_ptr %out %slot
OpStore %writer %value
OpBranch %join
%join = OpLabel
OpControlBarrier %group %device %order
%reader = OpAccessChain %word_ptr %out %slot
%read = OpLoad %word %reader
"""


def _storage_ordered(assembly):
    return workgroup_barrier.synchronized(
        assembly, execution._spirv_buffers(assembly)[0], 64, operation=STORAGE.name
    )


def test_storage_barrier_orders_both_pointers_to_the_same_output_word():

    assert _storage_ordered(_STORAGE)
    assert _storage_ordered(_STORAGE.replace("72", "328").replace("%slot", "%other"))
    assert _storage_ordered(_STORAGE.replace("72", "264")) is False
    assert (
        _storage_ordered(_STORAGE.replace("OpControlBarrier %group %device %order", ""))
        is False
    )
    for changed in (
        _STORAGE.replace("Binding 1", "Binding 0"),
        _STORAGE.replace("DescriptorSet 0", "DescriptorSet 1"),
        _STORAGE.replace("ArrayStride 4", "ArrayStride 8"),
        _STORAGE.replace("Offset 0", "Offset 4"),
        _STORAGE.replace("StorageBuffer", "Workgroup"),
        _STORAGE.replace("OpTypeInt 32 0", "OpTypeInt 32 1"),
        _STORAGE.replace("OpConstant %word 64", "OpConstant %word 63"),
        _STORAGE.replace("%out %slot\n%read", "%out %zero\n%read"),
        _STORAGE.replace("OpStore %writer", "OpStore %writer %extra\nOpStore %writer"),
        _EXCHANGE,
    ):
        assert _storage_ordered(changed) is None


def test_combined_barrier_orders_both_writes_before_either_read():
    def ordered(code):
        return workgroup_barrier.synchronized(
            code, execution._spirv_buffers(code)[0], 64, operation=COMBINED.name
        )

    write = "OpStore %tile %value"
    read = "%other = OpLoad %word %tile"
    wait = "OpControlBarrier %group %device %order"
    code = (
        _STORAGE.replace("72", "2376")
        .replace(
            "%zero = ",
            "%shared = OpTypePointer Workgroup %word\n%tile = OpVariable %shared Workgroup\n%zero = ",
        )
        .replace("OpBranch %join", f"{write}\nOpBranch %join")
        .replace(wait, f"{wait}\n{read}")
    )
    assert ordered(code)
    for partial in ("264", "2120"):
        assert ordered(code.replace("2376", partial)) is False
    for unknown in (
        code.replace(write, ""),
        code.replace(read, ""),
        code.replace("%out %slot\n%read", "%out %zero\n%read"),
        code.replace(write, f"OpBranch %other_block\n%other_block = OpLabel\n{write}"),
        code.replace(f"{wait}\n{read}", f"{read}\n{wait}"),
        code.replace(read, f"{read}\nOpBranch %later\n%later = OpLabel"),
    ):
        assert ordered(unknown) is None


def test_slang_and_dxc_identify_both_members_of_a_storage_access():
    direct = _STORAGE.replace("%word_ptr %out %slot", "%word_ptr %output %zero %slot")
    signed = direct.replace(
        "%zero = OpConstant %word 0", "%int = OpTypeInt 32 1\n%zero = OpConstant %int 0"
    )
    dxc = signed.replace("StorageBuffer", "Uniform").replace(
        "%block Block", "%block BufferBlock"
    )
    assert all(_storage_ordered(module) for module in (direct, signed, dxc))
    for unknown in (
        signed.replace("%zero %slot", "%device %slot"),
        signed.replace("OpConstant %word 64", "OpConstant %int 64"),
        signed.replace("OpTypeInt 32 1", "OpTypeInt 16 1"),
        signed.replace("StorageBuffer", "Uniform"),
        dxc.replace("Uniform", "StorageBuffer"),
        dxc.replace("%zero %slot\n%read", "%zero %order\n%read"),
    ):
        assert _storage_ordered(unknown) is None


@pytest.mark.parametrize("rendezvous", [0, 264])
def test_storage_fences_must_enclose_the_same_rendezvous(rendezvous):
    fence = "OpMemoryBarrier %device %order"
    wait = "OpControlBarrier %group %group %wait"
    split = _STORAGE.replace(
        "%order = OpConstant %word 72",
        f"%wait = OpConstant %word {rendezvous}\n%order = OpConstant %word 2120",
    ).replace("OpControlBarrier %group %device %order", f"{fence}\n{wait}\n{fence}")
    assert _storage_ordered(split)
    assert _storage_ordered(split.replace("2120", "264")) is False
    assert _storage_ordered(split.replace(wait, "")) is False
    for unknown in (
        split.replace(fence, "", 1),
        split.replace(fence, "OpMemoryBarrier %group %wait", 1),
        split.replace(wait, "OpControlBarrier %device %group %wait"),
        split.replace(wait, "OpControlBarrier %group %group %order"),
    ):
        assert _storage_ordered(unknown) is None


def test_rust_storage_bounds_guard_requires_the_same_array_and_slot():
    checked = _STORAGE.replace(
        "OpStore %writer", "%len = OpArrayLength %word %output 0\nOpStore %writer"
    ).replace(
        "%reader = OpAccessChain",
        """%ok = OpULessThan %bool %slot %len
OpSelectionMerge %end None
OpBranchConditional %ok %yes %no
%yes = OpLabel
OpBranch %end
%no = OpLabel
OpReturn
%end = OpLabel
%reader = OpInBoundsAccessChain""",
    )
    assert _storage_ordered(checked)
    for unknown in (
        checked.replace("%word %output 0", "%word %input 0"),
        checked.replace("%bool %slot", "%bool %zero"),
        checked.replace("%ok %yes %no", "%ok %no %yes"),
        checked.replace("OpReturn", "OpBranch %end"),
        checked.replace("OpBranch %end", "OpBranch %other"),
    ):
        assert _storage_ordered(unknown) is None


@barriers
def test_withheld_translation_requires_a_confirmed_native_result(barrier):
    source = probes.build(barrier, barrier.language).source
    result = Result(barrier, "input", "supported", sources=(source, source))
    native = dict(
        outcome="preserved",
        case="00000-native",
        runtime=HOST,
        execution={"status": "executed", "runtime": HOST},
        numericalMatch=True,
        inputUnchanged=True,
        outputGuardIntact=True,
    )

    def judge(**changes):
        return execution._judge(
            result,
            native | changes,
            None,
            {},
            False,
            execution.LOST_BARRIER,
            True,
            None,
            None,
            0,
        )

    for missing in (
        {"execution": None},
        {"numericalMatch": False},
        {"inputUnchanged": False},
        {"outputGuardIntact": None},
        {"runtime": "other-device"},
        {"case": "00001-native"},
        {"execution": {"status": "executed", "runtime": "other-device"}},
    ):
        checked = judge(**missing)
        assert checked.outcome == "supported" and checked.unrun and not checked.runtime
    checked = judge()
    assert checked.outcome == "wrong" and not checked.runtime
    assert execution.failure(checked.detail) == execution.LOST_BARRIER
    assert ("storage memory barrier" in checked.detail) == (barrier in PUBLISH_BUFFER)
    assert "not dispatched" in checked.detail


@barriers
def test_lavapipe_exchanges_the_published_word_and_withholds_a_racy_read(
    monkeypatch, barrier
):
    from tests.conformance import runner, runtimes

    _require_compiler(barrier)
    if not runtimes.provision(runtimes.RUNTIMES[HOST]).available:
        pytest.skip("requires lavapipe")
    source = probes.build(barrier, barrier.language).source
    stale = source.replace("i == 32u", "i == 31u")
    call = "Barrier(3u, 3u);" if barrier == FLAGGED else f"{barrier.name}();"
    absent = source.replace(call, "")
    stock = runner.run_suite

    def guarded(cases, *args, **kwargs):
        assert not {c.id for c in cases} & {
            "00003-translated",
            "00004-translated",
            "00005-native",
            "00005-translated",
            "00006-translated",
        }
        return stock(cases, *args, **kwargs)

    monkeypatch.setattr(runner, "run_suite", guarded)
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    cases = [
        Result(barrier, "input", "supported", sources=pair)
        for pair in (
            (source, source),
            (source, stale),
            (stale, source),
            (source, absent),
        )
    ]
    if barrier in PUBLISH_BUFFER:
        other = source.replace(
            call,
            (
                "GroupMemoryBarrierWithGroupSync();"
                if barrier != STORAGE
                else "workgroupBarrier();"
            ),
        )
        cases += [
            replace(cases[0], sources=(source, other)),
            replace(cases[0], sources=(other, source)),
        ]
    if barrier in BOTH:
        buffer_only = source.replace(call, f"{DEVICE.name}();")
        both = source.replace(
            call,
            "DeviceMemoryBarrier(); GroupMemoryBarrierWithGroupSync(); DeviceMemoryBarrier();",
        )
        cases += [
            replace(cases[0], sources=(source, translated))
            for translated in (buffer_only, both)
        ]
    (good, changed, bad_source, withheld, *wrong_memory), _ = execution.run(
        cases, HOST, workers=1
    )
    assert good.runtime == HOST and good.outcome == "supported", good
    assert changed.runtime == HOST and changed.outcome == "wrong"
    assert execution.failure(changed.detail) == execution.DIVERGED
    assert not bad_source.runtime and "native probe diverged" in bad_source.unrun
    assert (
        not withheld.runtime
        and execution.failure(withheld.detail) == execution.LOST_BARRIER
    )
    if barrier in PUBLISH_BUFFER:
        translated, native = wrong_memory[:2]
        assert not translated.runtime and translated.outcome == "wrong"
        assert execution.failure(translated.detail) == execution.LOST_BARRIER
        assert not native.runtime and "native probe did not run" in native.unrun
    if barrier in BOTH:
        buffer_only, both = wrong_memory[2:]
        assert (
            not buffer_only.runtime
            and execution.failure(buffer_only.detail) == execution.LOST_BARRIER
        )
        assert both.outcome == "supported" and both.runtime == HOST
