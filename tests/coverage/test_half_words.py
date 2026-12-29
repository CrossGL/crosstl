"""Check both lanes of each unsigned word conversion on Vulkan."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type


def _result(language, name):
    src, dst = ("uint", "float") if name == "f16tof32" else ("float", "uint")
    signature = Signature(Type(dst, (2,)), (Param(Type(src, (2,))),))
    group = "intrinsics" if language == "hlsl" else "hlsl"
    return Result(
        Feature(language, "function", name, signature, group=group, crossgl=name),
        "input",
        "supported",
    )


def _assembly(result):
    unpack = result.feature.name == "f16tof32"
    src, dst = ("uint", "float") if unpack else ("float", "uint")
    if result.feature.language == "slang":
        instructions = (
            [
                "OpUConvert %short2 %input",
                "OpBitcast %half2 %v0",
                "OpFConvert %float2 %v1",
            ]
            if unpack
            else [
                "OpFConvert %half2 %input",
                "OpBitcast %short2 %v0",
                "OpUConvert %uint2 %v1",
            ]
        )
    else:
        kind = "UnpackHalf2x16" if unpack else "PackHalf2x16"
        output = "float2" if unpack else "uint"
        instructions = [
            f"OpExtInst %{output} %glsl {kind} %{arg}" for arg in ("x", "y")
        ]
    return f"""
OpDecorate %in Binding 0
OpDecorate %out Binding 1
%glsl = OpExtInstImport "GLSL.std.450"
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%uint2 = OpTypeVector %uint 2
%float2 = OpTypeVector %float 2
%ushort = OpTypeInt 16 0
%short2 = OpTypeVector %ushort 2
%half = OpTypeFloat 16
%half2 = OpTypeVector %half 2
%input = OpTypeRuntimeArray %{src}
%output = OpTypeRuntimeArray %{dst}2
%a = OpTypeStruct %input
%b = OpTypeStruct %output
%pin = OpTypePointer StorageBuffer %a
%pout = OpTypePointer StorageBuffer %b
%in = OpVariable %pin StorageBuffer
%out = OpVariable %pout StorageBuffer
""" + "\n".join(f"%v{i} = {op}" for i, op in enumerate(instructions))


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize("name", ["f16tof32", "f32tof16"])
def test_every_word_matches_an_independent_half_conversion(language, name):
    result = _result(language, name)
    unpack = name == "f16tof32"
    data = execution.inputs("uin" if unpack else "fin")
    original = data.copy()
    words, operation, count, _ = execution._half_reference(
        result, _assembly(result), (data,)
    )
    assert count == 2 * execution.THREADS and operation == name
    for i in range(execution.THREADS):
        for j in (0, 1):
            value = data[i + j]
            if unpack:
                assert int(value) >> 16
                expanded = struct.unpack("<e", struct.pack("<I", value)[:2])[0]
                expected = struct.pack("<f", expanded)
            else:
                expected = struct.pack("<e", value)
            assert words[2 * i + j] == int.from_bytes(expected, "little")
    if unpack:
        assert {0, 0x8000, 0x0400, 0x7BFF, 0xFBFF} <= {
            int(word) & 65535 for word in data[: execution.THREADS + 1]
        }
    else:
        assert {1 + 2**-11, 1 + 3 * 2**-11, 65504, -65504} <= set(
            data[: execution.THREADS + 1]
        )
    assert np.all(words[count:] == execution._UNWRITTEN)
    np.testing.assert_array_equal(
        data[execution.THREADS + 1 :], original[execution.THREADS + 1 :]
    )


@pytest.mark.parametrize(
    "language,before,after",
    [
        ("hlsl", "GLSL.std.450", "other"),
        ("hlsl", "UnpackHalf2x16 %y", "PackHalf2x16 %y"),
        ("hlsl", "Binding 1", "Binding 2"),
        ("hlsl", "OpTypeRuntimeArray %uint", "OpTypeRuntimeArray %float"),
        ("slang", "OpTypeInt 16 0", "OpTypeInt 16 1"),
        ("slang", "OpTypeVector %float 2", "OpTypeVector %float 4"),
        ("slang", "OpBitcast", "OpFConvert"),
        ("slang", "OpFConvert %float2 %v1", "OpFConvert %float2 %other"),
    ],
)
def test_an_unverified_conversion_preserves_the_inputs(language, before, after):
    result = _result(language, "f16tof32")
    asm = _assembly(result)
    assert before in asm
    data = execution.inputs("uin")
    assert (
        execution._half_reference(result, asm.replace(before, after), (data,)) is None
    )
    np.testing.assert_array_equal(data, execution.inputs("uin"))


def test_neither_an_unchecked_signature_nor_a_stand_in_establishes_native_evidence():
    result = _result("slang", "f32tof16")
    feature, asm = result.feature, _assembly(result)
    data = execution.inputs("fin")
    for candidate in (
        replace(result, reference="slang"),
        replace(result, feature=replace(feature, signature=None)),
        replace(result, feature=replace(feature, name="f32tof16_")),
        replace(result, feature=replace(feature, name="asfloat16")),
    ):
        assert execution._half_reference(candidate, asm, (data,)) is None
    for invalid in ((), (data, data), (data.view(np.uint32),), (data[:-1],)):
        assert execution._half_reference(result, asm, invalid) is None
    np.testing.assert_array_equal(data, execution.inputs("fin"))


@pytest.mark.parametrize("language", ["hlsl", "slang"])
@pytest.mark.parametrize(
    "name,changed",
    [
        ("f16tof32", "a0 & 15u"),
        ("f32tof16", "clamp(a0, -4.0, 4.0)"),
    ],
)
def test_the_old_input_range_cannot_hide_a_conversion_bug(
    language, name, changed, monkeypatch
):
    if not lowering.can_lower(language):
        pytest.skip("requires the source compiler and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    result = _result(language, name)
    source = probes.build(result.feature, language).source
    broken = source.replace(f"{name}(a0)", f"{name}({changed})")
    assert source != broken
    cases = [
        replace(result, sources=pair)
        for pair in ((source, source), (source, broken), (broken, source))
    ]
    (good, bad, reference), used = execution.run(cases, "vulkan-lavapipe", workers=1)
    if not used:
        pytest.skip("no lavapipe runtime")
    assert good.outcome == "supported" and good.runtime == "vulkan-lavapipe"
    assert bad.outcome == "wrong" and bad.runtime == good.runtime
    assert "output words differ" in bad.detail
    assert reference.outcome == "supported" and not reference.runtime
    assert f"the native {name} wrote" in reference.unrun
