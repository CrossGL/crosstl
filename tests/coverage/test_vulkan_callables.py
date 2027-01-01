"""Check the ray generator and the callable stage independently."""

import os
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import execution, lowering, runner, validators
from tools.coverage import vulkan_callables as callables
from tools.coverage import vulkan_draws, vulkan_hits
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

RUNTIME = SimpleNamespace(id="vulkan-lavapipe", expect="llvmpipe")
SEEDS = (0x41140000, 0xC0A00000)  # 9.25, -5.0


def _reply(seed):
    # Caller output is one word. The callable records launch ID and extent,
    # the incoming argument and the returned four components, once only.
    return [
        seed,
        *range(0x4E880001, 0x4E880008),
        seed,
        1,
        0,
        0,
        0,
        1,
        1,
        1,
        0,
        0,
        0,
        0,
        seed,
        0xC1480000,
        0x40D80000,
        0x40200000,
        *range(0x3C880010, 0x3C880022),
    ]


@pytest.fixture
def launches(tmp_path):
    jobs = []
    records = {}
    for i, seed in enumerate(SEEDS):
        folder = tmp_path / str(i)
        folder.mkdir()
        job = folder / "request.json"
        jobs.append((seed, job))
        records[job] = dict(
            status="executed", runtime=RUNTIME.id, device="llvmpipe (33)", api="vulkan"
        )
        values = _reply(seed)
        (folder / "caller.bin").write_bytes(struct.pack("<8I", *values[:8]))
        (folder / "callable.bin").write_bytes(struct.pack("<34I", *values[8:]))
    return jobs, records


def test_every_return_value_launch_word_and_guard_is_observed(launches):
    jobs, records = launches
    data, result = callables._readback(RUNTIME, jobs, records)
    assert result["outcome"] == "preserved"
    assert list(data) == [*_reply(SEEDS[0]), *_reply(SEEDS[1])]
    for seed, job in jobs:
        for name in ("caller.bin", "callable.bin"):
            buffer = job.parent / name
            initial = buffer.read_bytes()
            for byte in range(0, len(initial), 4):
                changed = bytearray(initial)
                changed[byte + 3] ^= 0x80
                buffer.write_bytes(changed)
                data, result = callables._readback(RUNTIME, jobs, records)
                assert data is None and result["outcome"] == "diverged"
                assert "expected 0x" in result["message"]
            buffer.write_bytes(initial)


def test_the_second_reply_is_required(launches):
    jobs, records = launches
    for invalid in (
        [],
        jobs[:1],
        jobs[:1] * 2,
        jobs[::-1],
        [(SEEDS[0], jobs[1][1]), jobs[1]],
    ):
        _, result = callables._readback(RUNTIME, invalid, records)
        assert result["outcome"] == "unavailable"
    second = jobs[1][1]
    records.pop(second)
    _, result = callables._readback(RUNTIME, jobs, records)
    assert result["outcome"] == "unavailable"


@pytest.mark.parametrize(
    "field,value",
    [
        ("status", "unavailable"),
        ("runtime", "other"),
        ("api", "other"),
        ("api", ""),
        ("device", "llvmpipe (34)"),
        ("device", "other"),
    ],
)
def test_records_belong_to_the_same_execution_device(launches, field, value):
    jobs, records = launches
    records[jobs[1][1]][field] = value
    _, result = callables._readback(RUNTIME, jobs, records)
    assert result["outcome"] == "unavailable"


@pytest.mark.parametrize("name", ["caller.bin", "callable.bin"])
def test_a_partial_trace_cannot_establish_a_measurement(launches, name):
    jobs, records = launches
    buffer = jobs[1][1].parent / name
    initial = buffer.read_bytes()
    for broken in (initial[:-4], initial + b"\0", None):
        if broken is None:
            buffer.unlink()
        else:
            buffer.write_bytes(broken)
        _, result = callables._readback(RUNTIME, jobs, records)
        assert result["outcome"] == "unavailable"


@pytest.mark.parametrize("language", callables.LANGUAGES)
def test_only_the_exact_calling_interface_is_eligible(language):
    feature = construct_feature(language, callables.NAME)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for change in (
        dict(stage="callable"),
        dict(category="stage"),
        dict(target="other"),
        dict(language="wgsl"),
        dict(extension="other"),
        dict(group=""),
        dict(name="ray-payload"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for into in ("glsl", "spirv", "slang", "hlsl", "wgsl"):
        pair = replace(row, direction=PAIR, into=into)
        assert vulkan_draws.accepts(pair) == (
            into != language and into in callables.LANGUAGES
        )
        assert not vulkan_draws.accepts(replace(pair, reference="glsl"))
        assert not vulkan_draws.accepts(replace(pair, partner_target="other"))
    assert not vulkan_draws.accepts(replace(row, direction=PAIR, into="rust"))


_MODULE = """OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint RayGenerationKHR %1 "launch" %2 %3
OpDecorate %2 DescriptorSet 0
OpDecorate %2 Binding 0
OpDecorate %4 Block
OpMemberDecorate %4 0 Offset 0
OpDecorate %5 ArrayStride 4
%6 = OpTypeFloat 32
%7 = OpTypeVector %6 4
%8 = OpTypeStruct %7
%9 = OpTypePointer CallableDataKHR %8
%5 = OpTypeRuntimeArray %6
%4 = OpTypeStruct %5
%10 = OpTypePointer StorageBuffer %4
%11 = OpTypePointer StorageBuffer %6
%12 = OpTypeVoid
%13 = OpTypeFunction %12
%14 = OpTypeInt 32 0
%15 = OpConstant %14 0
%16 = OpConstantNull %8
%17 = OpConstant %14 1
%18 = OpConstant %14 8
%2 = OpVariable %10 StorageBuffer
%3 = OpVariable %9 CallableDataKHR
%1 = OpFunction %12 None %13
%19 = OpLabel
OpStore %3 %16
OpExecuteCallableKHR %15 %3
%20 = OpLoad %8 %3
%21 = OpCompositeExtract %6 %20 0 0
%22 = OpAccessChain %11 %2 %15 %15
OpStore %22 %21
OpReturn
OpFunctionEnd
"""


def test_preflight_allows_an_observable_guard_store_and_repeated_call():
    assert callables.entry(_MODULE) == "launch"
    assert callables.entry(_MODULE.replace("%2 %15 %15", "%2 %15 %17")) == "launch"
    call = "OpExecuteCallableKHR %15 %3"
    assert callables.entry(_MODULE.replace(call, call + "\n" + call)) == "launch"


@pytest.mark.parametrize(
    "before,after",
    [
        ("Binding 0", "Binding 1"),
        ("DescriptorSet 0", "DescriptorSet 1"),
        ("Offset 0", "Offset 4"),
        ("ArrayStride 4", "ArrayStride 8"),
        ("OpTypeVector %6 4", "OpTypeVector %6 3"),
        ("OpTypeStruct %7", "OpTypeStruct %7 %7"),
        ("OpTypeRuntimeArray %6", "OpTypeRuntimeArray %7"),
        ("RayGenerationKHR", "CallableKHR"),
        ("Logical GLSL450", "Logical Vulkan"),
        (
            "OpCapability RayTracingKHR",
            "OpCapability RayTracingKHR\nOpCapability Float64",
        ),
        ("OpStore %3 %16", ""),
        ("OpStore %3 %16", "%23 = OpLoad %8 %3\nOpStore %3 %16"),
        ("OpExecuteCallableKHR %15", "OpExecuteCallableKHR %17"),
        (
            "OpExecuteCallableKHR %15",
            "%23 = OpIAdd %14 %15 %15\nOpExecuteCallableKHR %23",
        ),
        ("%2 %15 %15", "%2 %15 %18"),
    ],
)
def test_unsafe_or_incompatible_callers_are_never_submitted(before, after):
    assert before in _MODULE
    with pytest.raises(InterfaceChanged):
        callables.entry(_MODULE.replace(before, after))


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1", reason="needs a Vulkan device"
)
def test_observe_the_raw_caller_and_check_the_trace_independently():
    runtime = runtimes.RUNTIMES["vulkan-lavapipe"]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires GLSL and SPIR-V validators")
    row = runner.run_output(construct_feature("glsl", callables.NAME), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    call = "executeCallableEXT(0u, 0);"
    controls = [
        ("data.color.x", "data.color.y", "caller word 0"),
        ("data.color.x", "9.25", "Reply -5.0"),
        ("outp[0]", "outp[1]", "caller word 0"),
        ("0.0, 0.0);", "0.0, 1.0);", "callable trace word 11"),
        (call, call + call, "callable trace word 1 "),
        (call, "", "caller word 0"),
    ]
    jobs = [row]
    for before, after, _ in controls:
        assert before in native and before in translated
        bad = translated.replace(before, after)
        jobs.extend(
            [
                replace(row, sources=(native, bad)),
                replace(row, sources=(native.replace(before, after), bad)),
            ]
        )
    # A bad callable table index and an out-of-bounds store cannot be tested
    # by blindly handing them to the driver.
    unsafe = [
        (call, "executeCallableEXT(1u, 0);", "table index zero"),
        ("outp[0]", "outp[8]", "outside the bound fixture"),
        ("binding = 0", "binding = 1", "binding, offset or stride"),
    ]
    for before, after, _ in unsafe:
        assert before in translated
        jobs.append(replace(row, sources=(native, translated.replace(before, after))))
    checked, used = execution.run(jobs, runtime.id, workers=1)
    assert used == [runtime.id]
    assert checked[0].runtime == runtime.id and checked[0].outcome == "supported"
    for i, (_, _, reason) in enumerate(controls):
        wrong, both = checked[1 + i * 2 : 3 + i * 2]
        assert wrong.outcome == "wrong" and wrong.runtime == runtime.id
        assert (
            execution.failure(wrong.detail) == execution.DIVERGED
            and reason in wrong.detail
        )
        assert (
            not both.runtime
            and "native probe diverged" in both.unrun
            and reason in both.unrun
        )
    for failed, (_, _, reason) in zip(checked[-len(unsafe) :], unsafe):
        assert not failed.runtime and reason in failed.unrun


def test_wrapper_can_only_zero_private_state_before_the_call():
    wrapper = """%1 = OpFunction %12 None %13
%24 = OpLabel
OpStore %23 %16
%25 = OpFunctionCall %12 %26
OpReturn
OpFunctionEnd
%26 = OpFunction %12 None %13"""
    source = _MODULE.replace(
        "%1 = OpFunction %12 None %13",
        "%27 = OpTypePointer Private %8\n%23 = OpVariable %27 Private\n" + wrapper,
    )
    assert callables.entry(source) == "launch"
    assert callables.entry(source.replace("OpStore %23 %16\n", "")) == "launch"
    for bad in ("OpStore %3 %16", "OpStore %23 %16\nOpStore %23 %16"):
        with pytest.raises(InterfaceChanged):
            callables.entry(source.replace("OpStore %23 %16", bad))


@pytest.mark.parametrize("minor", [3, 6])
def test_do_not_retarget_a_different_vulkan_version(tmp_path, minor):
    def lower(*args):
        return f"; Version: 1.{minor}\n" + _MODULE, ""

    module, reason = callables._compile(tmp_path / "bin", "spirv", _MODULE, lower)
    assert module is None and reason["outcome"] == "unavailable"
    assert "Vulkan 1.2" in reason["message"]
    assert not (tmp_path / "bin").exists()


@pytest.mark.parametrize("language", ("glsl", "hlsl", "slang", "spirv", "rust"))
def test_callee_is_distinct_from_a_ray_generation_caller(language):
    feature = construct_feature(language, "callable")
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert vulkan_draws.accepts(row) and execution.executable(row)
    for change in (
        dict(name=callables.NAME),
        dict(stage="ray-generation"),
        dict(category="graphics"),
        dict(group=callables.GROUP),
        dict(language="wgsl"),
        dict(target="other"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )


_CALLEE = """\
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint CallableKHR %1 "CallableMain" %2
%3 = OpTypeFloat 32
%4 = OpTypeVector %3 4
%5 = OpTypeStruct %4
%6 = OpTypePointer IncomingCallableDataKHR %5
%2 = OpVariable %6 IncomingCallableDataKHR
%7 = OpTypeVoid
%8 = OpTypeFunction %7
%1 = OpFunction %7 None %8
%9 = OpLabel
%10 = OpLoad %5 %2
OpStore %2 %10
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("CallableKHR", "RayGenerationKHR"),
        ('"CallableMain" %2', '"CallableMain"'),
        ("IncomingCallableDataKHR", "IncomingRayPayloadKHR"),
        ("OpTypeVector %3 4", "OpTypeVector %3 3"),
        ("OpTypeFloat 32", "OpTypeInt 32 0"),
        ("OpReturn", "OpExecuteCallableKHR %10 %2\nOpReturn"),
        ("OpFunctionEnd", "OpFunctionEnd\n%11 = OpVariable %6 Uniform"),
    ],
)
def test_callee_has_one_incoming_value_and_no_descriptors(before, after):
    assert vulkan_hits.entry(_CALLEE, "callee") == "CallableMain"
    assert before in _CALLEE
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(_CALLEE.replace(before, after), "callee")


def test_callee_returns_four_components_and_leaves_the_whole_audit_buffer_intact(
    launches,
):
    jobs, records = launches
    wanted = []
    for (seed, job), alpha in zip(jobs, (0xC1980000, 0x409C0000), strict=True):
        result = [0x3F800000, 0, 0, 0x3F800000, seed, alpha, 0x4E880006, 0x4E880007]
        audit = [seed, 0, *range(0x3C880002, 0x3C880022)]
        (job.parent / "caller.bin").write_bytes(struct.pack("<8I", *result))
        (job.parent / "callable.bin").write_bytes(struct.pack("<34I", *audit))
        wanted.extend(result + audit)

    def read():
        return callables._readback(RUNTIME, jobs, records, stage="callee")

    data, record = read()
    assert list(data) == wanted and record["outcome"] == "preserved"
    for _, job in jobs:
        for name in ("caller.bin", "callable.bin"):
            path = job.parent / name
            saved = path.read_bytes()
            for byte in range(3, len(saved), 4):
                changed = bytearray(saved)
                changed[byte] ^= 0x80
                path.write_bytes(changed)
                data, record = read()
                assert data is None and record["outcome"] == "diverged"
            path.write_bytes(saved[:-4])
            assert read()[1]["outcome"] == "unavailable"
            path.write_bytes(saved)
    records[job]["device"] = "llvmpipe (other)"
    assert read()[1]["outcome"] == "unavailable"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Vulkan callable probes",
)
def test_original_and_translated_callees_replace_the_poisoned_argument():
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the GLSL compiler and SPIR-V tools")
    row = runner.run_output(construct_feature("glsl", "callable"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    literal = "vec4(1.0, 0.0, 0.0, 1.0)"
    assert all(text.count(literal) == 1 for text in row.sources)
    partial = translated.replace(literal, "vec4(1.0, 0.0, data.color.z, 1.0)")
    damaged = translated.replace(literal, "vec4(1.0, 0.0, 0.0, 0.0)")
    jobs = [
        row,
        replace(row, sources=(native, partial)),
        replace(row, sources=(native, damaged)),
        replace(row, sources=(native.replace(literal, "vec4(0.0)"), damaged)),
    ]
    (good, leak, alpha, bad_reference), used = execution.run(
        jobs, runtime.id, workers=1
    )
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for bad, word in ((leak, 2), (alpha, 3)):
        assert bad.runtime == runtime.id and bad.outcome == "wrong"
        assert execution.failure(bad.detail) == execution.DIVERGED
        assert f"caller word {word}" in bad.detail
    assert not bad_reference.runtime and "native probe diverged" in bad_reference.unrun
