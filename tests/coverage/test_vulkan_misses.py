"""Every observed shader record uses the actual miss stage and a separate fixed caller."""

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
    vulkan_hits,
    vulkan_misses,
)
from tools.coverage.model import PAIR, Result

from .construct_grammar import construct_feature

NAME = vulkan_misses.NAME
LANGUAGES = ("glsl", "hlsl", "slang", "spirv")
RUNTIME = SimpleNamespace(id="vulkan-lavapipe", expect="llvmpipe")


@pytest.mark.parametrize("language", LANGUAGES)
def test_only_explicit_shader_record_probes_run(language):
    feature = construct_feature(language, NAME)
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert execution.executable(row) and vulkan_draws.accepts(row)
    assert vulkan_draws.accepts(replace(row, direction="output"))
    for change in (
        dict(stage="ray-generation"),
        dict(group=""),
        dict(language="rust"),
        dict(category="stage"),
        dict(extension="other"),
        dict(target="other"),
        dict(name="ray-payload"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    for into in (*LANGUAGES, "rust", "wgsl"):
        pair = replace(row, direction=PAIR, into=into)
        assert vulkan_draws.accepts(pair) == (into != language and into in LANGUAGES)
        assert not vulkan_draws.accepts(replace(pair, partner_target="another"))
        assert not vulkan_draws.accepts(replace(pair, reference="glsl"))


_MISS = """\
OpCapability RayTracingKHR
OpExtension "SPV_KHR_ray_tracing"
OpMemoryModel Logical GLSL450
OpEntryPoint MissKHR %1 "selected" %2 %3
OpMemberDecorate %4 0 Offset 0
OpDecorate %4 Block
%5 = OpTypeFloat 32
%6 = OpTypeVector %5 4
%7 = OpTypeStruct %6
%4 = OpTypeStruct %6
%8 = OpTypePointer ShaderRecordBufferKHR %4
%9 = OpTypePointer IncomingRayPayloadKHR %7
%10 = OpTypePointer ShaderRecordBufferKHR %6
%11 = OpTypePointer IncomingRayPayloadKHR %6
%12 = OpTypeInt 32 0
%13 = OpConstant %12 0
%2 = OpVariable %8 ShaderRecordBufferKHR
%3 = OpVariable %9 IncomingRayPayloadKHR
%14 = OpTypeVoid
%15 = OpTypeFunction %14
%1 = OpFunction %14 None %15
%16 = OpLabel
%17 = OpAccessChain %10 %2 %13
%18 = OpLoad %6 %17
%19 = OpAccessChain %11 %3 %13
OpStore %19 %18
OpReturn
OpFunctionEnd
"""


@pytest.mark.parametrize(
    "old,new",
    [
        ("MissKHR", "ClosestHitKHR"),
        ('"selected" %2 %3', '"selected" %3'),
        ("OpMemberDecorate %4 0 Offset 0", ""),
        ("OpDecorate %4 Block", ""),
        ("Offset 0", "Offset 16"),
        ("OpTypeVector %5 4", "OpTypeVector %5 3"),
        ("OpTypeFloat 32", "OpTypeInt 32 0"),
        ("OpConstant %12 0", "OpConstant %12 1"),
        ("OpStore %19", "OpStore %17"),
        ("OpReturn", "OpKill"),
        ("OpReturn", "%28 = OpVectorShuffle %6 %18 %18 0 1 2 4294967295\nOpReturn"),
        (
            "OpStore %19 %18",
            "%28 = OpAccessChain %11 %2 %13 %29\nOpStore %19 %18\n%29 = OpConstant %12 4",
        ),
        ("OpFunctionEnd", "OpFunctionEnd\n%25 = OpVariable %8 ShaderRecordBufferKHR"),
    ],
)
def test_reject_changed_record_or_payload_before_dispatch(old, new):
    assert vulkan_misses.entry(_MISS) == "selected"
    assert old in _MISS
    with pytest.raises(InterfaceChanged):
        vulkan_misses.entry(_MISS.replace(old, new))


def test_no_implicit_rust_record_offset(tmp_path):
    def unexpected(*args):
        pytest.fail("An unsupported miss stage must not be compiled for dispatch")

    module, refusal = vulkan_callables._compile(
        tmp_path / "rust", "rust", "probe", unexpected, stage="miss"
    )
    assert module is None and refusal["outcome"] == "unavailable"


def _reply(seed):
    if seed == 0x41140000:
        first = (seed, 0xC1480000, 0x40D80000, 0x40200000)
        second = (0xC0D00000, 0x41040000, 0xC0340000, 0x41580000)
    else:
        assert seed == 0xC0A00000
        first = (seed, 0x41480000, 0xC0D80000, 0xC0200000)
        second = (0x40D00000, 0xC1040000, 0x40340000, 0xC1580000)
    sent = (0xC27C0000, 0x42000000, 0x41980000, 0xC1A80000)
    return [
        *first,
        *second,
        *range(0x4E880008, 0x4E88000C),
        seed,
        2,
        0,
        0,
        0,
        2,
        1,
        1,
        *sent,
        *first,
        1,
        0,
        0,
        2,
        1,
        1,
        *sent,
        *second,
        *range(0x3C88001E, 0x3C880022),
    ]


def _plain_reply(seed):
    black = [0, 0, 0, 0x3F800000]
    return [
        *black,
        *black,
        *range(0x4E880008, 0x4E88000C),
        seed,
        2,
        0,
        0,
        0,
        2,
        1,
        1,
        seed,
        0xC0F00000,
        0x40D80000,
        0xC1980000,
        *black,
        1,
        0,
        0,
        2,
        1,
        1,
        0x40500000,
        seed,
        0xC1480000,
        0x409C0000,
        *black,
        *range(0x3C88001E, 0x3C880022),
    ]


@pytest.mark.parametrize(
    "stage,expected_reply", [("miss", _reply), ("plain-miss", _plain_reply)]
)
def test_all_returned_components_launch_words_and_guards_are_observed(
    tmp_path, stage, expected_reply
):
    launches = []
    responses = {}
    for seed in (0x41140000, 0xC0A00000):
        directory = tmp_path / str(seed)
        directory.mkdir()
        job = directory / "execute.json"
        launches.append((seed, job))
        responses[job] = dict(
            status="executed", runtime=RUNTIME.id, device="llvmpipe", api="vulkan"
        )
        words = expected_reply(seed)
        (directory / "caller.bin").write_bytes(struct.pack("<12I", *words[:12]))
        (directory / "miss.bin").write_bytes(struct.pack("<34I", *words[12:]))

    def read():
        return vulkan_callables._readback(RUNTIME, launches, responses, stage=stage)

    data, record = read()
    assert record["outcome"] == "preserved"
    assert list(data) == [*expected_reply(0x41140000), *expected_reply(0xC0A00000)]
    for _, job in launches:
        for filename in ("caller.bin", "miss.bin"):
            path = job.parent / filename
            expected = path.read_bytes()
            for byte in range(3, len(expected), 4):
                changed = bytearray(expected)
                changed[byte] ^= 0x80
                path.write_bytes(changed)
                data, record = read()
                assert data is None and record["outcome"] == "diverged"
            path.write_bytes(expected[:-4])
            assert read()[1]["outcome"] == "unavailable"
            path.write_bytes(expected)
    responses[job]["device"] = "llvmpipe (other)"
    assert read()[1]["outcome"] == "unavailable"


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Vulkan miss probes",
)
def test_real_miss_program_and_reference_are_checked_separately():
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the GLSL compiler and SPIR-V tools")
    row = runner.run_output(construct_feature("glsl", NAME), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    read = "record.color"
    assert all(read in source for source in row.sources)
    damage = translated.replace(read, read + ".wzyx")
    # The moved record is valid SPIR-V, but would read beyond the
    # sixteen data bytes that follow the selected shader group handle.
    field = "buffer Record {\n    vec4 color;"
    assert field in translated
    outside = translated.replace(
        field, "buffer Record {\n    layout(offset=16) vec4 color;"
    )
    jobs = [
        row,
        replace(row, sources=(native, damage)),
        replace(
            row,
            sources=(
                native,
                translated.replace(read, "vec4(record.color.x, -12.5, 6.75, 2.5)"),
            ),
        ),
        replace(row, sources=(native.replace(read, read + ".wzyx"), damage)),
        replace(row, sources=(native, outside)),
    ]
    (good, swapped, fixed, reference, unsafe), used = execution.run(
        jobs, runtime.id, workers=1
    )
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for bad, word in ((swapped, 0), (fixed, 5)):
        assert bad.runtime == runtime.id and bad.outcome == "wrong"
        assert execution.failure(bad.detail) == execution.DIVERGED
        assert f"caller word {word}" in bad.detail
    assert not reference.runtime and "native probe diverged" in reference.unrun
    assert not unsafe.runtime and "offset zero" in unsafe.unrun


@pytest.mark.parametrize("language", LANGUAGES)
def test_plain_miss_requires_its_own_stage_and_no_record(language):
    feature = construct_feature(language, "miss")
    row = Result(feature, "input", "supported", sources=("native", "translated"))
    assert vulkan_draws.accepts(row) and execution.executable(row)
    for change in (
        dict(category="graphics"),
        dict(group=vulkan_misses.GROUP),
        dict(name=NAME),
        dict(stage="closest-hit"),
        dict(language="wgsl"),
        dict(target="other"),
    ):
        assert not vulkan_draws.accepts(
            replace(row, feature=replace(feature, **change))
        )
    with pytest.raises(InterfaceChanged):
        vulkan_hits.entry(_MISS, "plain-miss")


@pytest.mark.skipif(
    os.environ.get("CROSSTL_CONFORMANCE_NATIVE") != "1",
    reason="set CROSSTL_CONFORMANCE_NATIVE=1 for Vulkan miss probes",
)
def test_plain_miss_replaces_each_incoming_payload():
    runtime = runtimes.RUNTIMES[RUNTIME.id]
    device = runtimes.provision(runtime)
    if not device.available:
        pytest.skip(device.reason)
    if not lowering.can_lower("glsl") or not validators.available("spirv"):
        pytest.skip("requires the GLSL compiler and SPIR-V tools")
    row = runner.run_output(construct_feature("glsl", "miss"), "glsl")
    assert row.outcome == "supported" and row.sources
    native, translated = row.sources
    literal = "vec4(0.0, 0.0, 0.0, 1.0)"
    assert all(text.count(literal) == 1 for text in row.sources)
    # Keep one incoming component, then independently corrupt only alpha.
    partial = translated.replace(literal, "vec4(0.0, payload.color.y, 0.0, 1.0)")
    damaged = translated.replace(literal, "vec4(0.0)")
    jobs = [
        row,
        replace(row, sources=(native, partial)),
        replace(row, sources=(native, damaged)),
        replace(row, sources=(native.replace(literal, "vec4(0.0)"), damaged)),
    ]
    (good, leak, alpha, reference), used = execution.run(jobs, runtime.id, workers=1)
    assert used == [runtime.id]
    assert good.runtime == runtime.id and good.outcome == "supported"
    for bad, word in ((leak, 1), (alpha, 3)):
        assert bad.runtime == runtime.id and bad.outcome == "wrong"
        assert execution.failure(bad.detail) == execution.DIVERGED
        assert f"caller word {word}" in bad.detail
    assert not reference.runtime and "native probe diverged" in reference.unrun


@pytest.mark.parametrize("name", [NAME, "miss"])
def test_a_miss_stage_without_its_sources_or_profile_requires_a_new_draw(name):
    row = Result(
        construct_feature("glsl", name),
        PAIR,
        "supported",
        sources=("original", "translated"),
        into="slang",
        runtime=RUNTIME.id,
    )
    assert execution.executable(row)
    missing = [replace(row, sources=()), replace(row, partner_target="other")]
    replayed, used = execution.run(missing, RUNTIME.id, workers=1)
    assert not used
    assert all(not item.runtime and item.unrun for item in replayed)
