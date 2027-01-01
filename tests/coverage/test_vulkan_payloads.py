"""Check the selected ray generator independently of the fixed miss stage."""

import os
import struct
from dataclasses import replace
from types import SimpleNamespace

import pytest

from tests.conformance import runtimes
from tests.conformance.interface import InterfaceChanged
from tools.coverage import (
    execution,
    lowering,
    runner,
    validators,
    vulkan_callables,
    vulkan_draws,
    vulkan_payloads,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

NAME = vulkan_payloads.NAME
LANGUAGES = ("glsl", "hlsl", "slang", "spirv")
RUNTIME = SimpleNamespace(id="vulkan-lavapipe", expect="llvmpipe")


@pytest.mark.parametrize("language", LANGUAGES)
def test_only_the_exact_ray_payload_probe_runs(language):
    feature = construct_feature(language, NAME)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for change in (
        dict(stage="miss"),
        dict(group=""),
        dict(language="rust"),
        dict(category="stage"),
        dict(extension="other"),
        dict(target="other"),
        dict(name="ray-callable-data"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for into in (*LANGUAGES, "rust", "wgsl"):
        pair = replace(row, direction=PAIR, into=into)
        assert vulkan_draws.accepts(pair) == (into != language and into in LANGUAGES)
        assert not vulkan_draws.accepts(replace(pair, partner_target="another"))
        assert not vulkan_draws.accepts(replace(pair, reference="glsl"))


# A single valid caller, in the numeric disassembly inspected after spirv-val.
_CALLER = """\
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint RayGenerationKHR %4 "main" %10 %19 %33
OpDecorate %19 Binding 1
OpDecorate %19 DescriptorSet 0
OpDecorate %30 ArrayStride 4
OpDecorate %31 Block
OpMemberDecorate %31 0 Offset 0
OpDecorate %33 Binding 0
OpDecorate %33 DescriptorSet 0
%2 = OpTypeVoid
%3 = OpTypeFunction %2
%6 = OpTypeFloat 32
%7 = OpTypeVector %6 4
%8 = OpTypeStruct %7
%9 = OpTypePointer RayPayloadKHR %8
%10 = OpVariable %9 RayPayloadKHR
%11 = OpTypeInt 32 1
%12 = OpConstant %11 0
%13 = OpConstant %6 0
%14 = OpConstantComposite %7 %13 %13 %13 %13
%15 = OpTypePointer RayPayloadKHR %7
%17 = OpTypeAccelerationStructureKHR
%18 = OpTypePointer UniformConstant %17
%19 = OpVariable %18 UniformConstant
%21 = OpTypeInt 32 0
%22 = OpConstant %21 0
%23 = OpConstant %21 255
%24 = OpConstant %21 1
%25 = OpTypeVector %6 3
%26 = OpConstantComposite %25 %13 %13 %13
%27 = OpConstant %6 1
%28 = OpConstantComposite %25 %13 %13 %27
%29 = OpConstant %6 100
%30 = OpTypeRuntimeArray %6
%31 = OpTypeStruct %30
%32 = OpTypePointer StorageBuffer %31
%33 = OpVariable %32 StorageBuffer
%34 = OpTypePointer RayPayloadKHR %6
%37 = OpTypePointer StorageBuffer %6
%4 = OpFunction %2 None %3
%5 = OpLabel
%16 = OpAccessChain %15 %10 %12
OpStore %16 %14
%20 = OpLoad %17 %19
OpTraceRayKHR %20 %22 %23 %22 %24 %22 %26 %13 %28 %29 %10
%35 = OpAccessChain %34 %10 %12 %22
%36 = OpLoad %6 %35
%38 = OpAccessChain %37 %33 %12 %12
OpStore %38 %36
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "before,after",
    [
        ("RayGenerationKHR", "ClosestHitKHR"),
        ("GLSL450", "Vulkan"),
        ("OpCapability RayTracingKHR", "OpCapability RayQueryKHR"),
        ("OpExtension", 'OpExtension "SPV_KHR_ray_query"\nOpExtension'),
        ('"main" %10 %19 %33', '"main" %10 %19'),
        ("DescriptorSet 0", "DescriptorSet 1"),
        ("Binding 1", "Binding 2"),
        ("Offset 0", "Offset 4"),
        ("ArrayStride 4", "ArrayStride 8"),
        ("OpTypeVector %6 4", "OpTypeVector %6 3"),
        ("OpTypeFloat 32", "OpTypeInt 32 1"),
        ("OpStore %16 %14", ""),
        ("%20 %22 %23", "%20 %23 %23"),
        ("OpConstant %21 255", "OpConstant %21 1"),
        ("%23 %22 %24", "%23 %24 %24"),
        ("%23 %22 %24", "%23 %22 %22"),
        ("%24 %22 %26", "%24 %24 %26"),
        ("%13 %28 %29", "%13 %26 %29"),
        ("%13 %28 %29", "%29 %28 %13"),
        ("OpConstant %6 100", "OpConstant %6 -1"),
        ("%33 %12 %12", "%33 %12 %23"),
        ("%10 %12 %22", "%10 %12 %23"),
        ("OpReturn", "OpKill"),
        ("OpFunctionEnd", "OpFunctionEnd\n%42 = OpVariable %32 StorageBuffer"),
        ("OpConstantComposite %7 %13 %13 %13 %13", "OpConstantNull %7"),
    ],
)
def test_unsafe_addresses_and_unobserved_table_changes_are_rejected(before, after):
    assert before in _CALLER
    with pytest.raises(InterfaceChanged):
        vulkan_payloads.entry(_CALLER.replace(before, after))


def test_query_requirement_and_scene_binding_are_explicit():
    assert vulkan_payloads.entry(_CALLER) == ("main", False)
    query = _CALLER.replace(
        "OpExtension",
        'OpCapability RayQueryKHR\nOpExtension "SPV_KHR_ray_query"\nOpExtension',
    )
    assert vulkan_payloads.entry(query) == ("main", True)
    swapped = _CALLER.replace("%19 Binding 1", "%19 Binding 0").replace(
        "%33 Binding 0", "%33 Binding 1"
    )
    with pytest.raises(InterfaceChanged):
        vulkan_payloads.entry(swapped)
    assert vulkan_payloads.entry(swapped, scene_first=True) == ("main", False)


def test_only_an_implicit_t0_scene_and_u0_result_need_a_shift():
    source = "RaytracingAccelerationStructure scene : register(t0);\nRWStructuredBuffer<float> outp : register(u0);"
    for lang in ("hlsl", "slang"):
        assert vulkan_payloads.separate_registers(lang, source)
        for variant in (
            source.replace("t0", "t1"),
            source.replace("u0", "u1"),
            "[[vk::binding(1)]]\n" + source,
            source + "\nSamplerState s : register(s0);",
        ):
            assert not vulkan_payloads.separate_registers(lang, variant)
    assert not vulkan_payloads.separate_registers("glsl", source)


def test_both_launches_require_the_caller_miss_trace_and_every_guard(tmp_path):
    launches = []
    responses = {}
    for seed in (0x41140000, 0xC0A00000):
        folder = tmp_path / str(seed)
        folder.mkdir()
        job = folder / "execute.json"
        launches.append((seed, job))
        responses[job] = dict(
            status="executed", runtime=RUNTIME.id, device="llvmpipe", api="vulkan"
        )
        (folder / "caller.bin").write_bytes(
            struct.pack("<8I", seed, *range(0x4E880001, 0x4E880008))
        )
        (folder / "payload.bin").write_bytes(
            struct.pack(
                "<12II11f10I",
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
                -12.5,
                6.75,
                2.5,
                0,
                0,
                0,
                0,
                0,
                1,
                0,
                100,
                0,
                *range(0x3C880019, 0x3C880022),
            )
        )

    def observed():
        return vulkan_callables._readback(RUNTIME, launches, responses, stage="payload")

    assert observed()[1]["outcome"] == "preserved"
    for _, job in launches:
        for filename in ("caller.bin", "payload.bin"):
            path = job.parent / filename
            good = path.read_bytes()
            for byte in range(3, len(good), 4):
                changed = bytearray(good)
                changed[byte] ^= 0x80
                path.write_bytes(changed)
                data, verdict = observed()
                assert data is None and verdict["outcome"] == "diverged"
            path.write_bytes(good[:-4])
            assert observed()[1]["outcome"] == "unavailable"
            path.write_bytes(good)
    responses[job] = dict(status="unavailable", reason="missing ray tracing extension")
    assert observed()[1]["outcome"] == "unavailable"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Vulkan ray payload probes",
)
def test_caller_reads_the_miss_reply_and_uses_the_expected_ray():
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the GLSL compiler and SPIR-V tools")
    row = runner.run_output(construct_feature("glsl", NAME), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    read = "payload.color.x"
    assert all(read in source for source in row.sources)
    damage = translated.replace(read, "payload.color.y")
    # A repeated trace leaves the same caller result. Only the observer
    # can tell us how many calls the ray generator actually made.
    (trace,) = (line for line in translated.splitlines() if "traceRayEXT(" in line)
    twice = translated.replace(trace, trace + "\n" + trace)
    jobs = [
        row,
        replace(row, sources=(native, damage)),
        replace(row, sources=(native, twice)),
        replace(row, sources=(native, translated.replace(read, "9.25"))),
        replace(
            row,
            sources=(
                native,
                translated.replace("gl_RayFlagsNoneEXT", "gl_RayFlagsOpaqueEXT"),
            ),
        ),
        replace(row, sources=(native.replace(read, "payload.color.y"), damage)),
        replace(row, sources=(native, translated.replace("outp[0]", "outp[8]"))),
    ]
    (good, swapped, repeated, fixed, flags, reference, unsafe), used = execution.run(
        jobs, runtime.id, workers=1
    )
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for row, message in (
        (swapped, "Reply 9.25, caller word 0"),
        (repeated, "payload trace word 1 expected"),
        (fixed, "Reply -5.0, caller word 0"),
        (flags, "payload trace word 24"),
    ):
        assert row.runtime == runtime.id and row.outcome == "wrong"
        assert execution.failure(row.detail) == execution.DIVERGED
        assert message in row.detail
    assert not reference.runtime and "native probe diverged" in reference.unrun
    assert not unsafe.runtime and "outside the ray fixture" in unsafe.unrun
