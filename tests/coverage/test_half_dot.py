"""DXC rounds the two products of dot2add to half and adds them in float on Vulkan."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type

_HALF2 = Param(Type("half", (2,)))
_SIGNATURE = Signature(Type("float"), (_HALF2, _HALF2, Param(Type("float"))))
_RESULT = Result(
    Feature(
        "hlsl", "function", "dot2add", _SIGNATURE, group="intrinsics", crossgl="dot2add"
    ),
    "input",
    "supported",
)
_ASSEMBLY = """
OpDecorate %in Binding 0
OpDecorate %out Binding 1
%float = OpTypeFloat 32
%half = OpTypeFloat 16
%half2 = OpTypeVector %half 2
%float2 = OpTypeVector %float 2
%array = OpTypeRuntimeArray %float
%block = OpTypeStruct %array
%ptr = OpTypePointer StorageBuffer %block
%in = OpVariable %ptr StorageBuffer
%out = OpVariable %ptr StorageBuffer
%product = OpFMul %half2 %a %b
%wide = OpFConvert %float2 %product
%x = OpCompositeExtract %float %wide 0
%y = OpCompositeExtract %float %wide 1
%dot = OpFAdd %float %x %y
%result = OpFAdd %float %dot %accumulator
"""


def test_every_product_is_rounded_but_the_accumulator_is_not():
    source = execution.inputs("fin")
    original = source.copy()
    words, operation, count, _ = execution._half_reference(
        _RESULT, _ASSEMBLY, (source,)
    )
    assert operation == "dot2add" and count == execution.THREADS
    np.testing.assert_array_equal(source, original)
    for i in range(count):
        a, b, c, d = (int(float(x) * 256) / 256 for x in original[i : i + 4])
        first, second = struct.unpack("<ee", struct.pack("<ee", a * c, b * d))
        total = struct.unpack("<f", struct.pack("<f", first + second))[0]
        expected = struct.pack("<f", total + float(original[i + 4]))
        assert words[i] == int.from_bytes(expected, "little")
    # This lane also distinguishes rounding the sum or the accumulator to half.
    assert words[2] == 0xC1A8DCE1
    assert np.all(words[count:] == execution._UNWRITTEN)


@pytest.mark.parametrize(
    "before,after",
    [
        ("Binding 1", "Binding 3"),
        ("OpTypeRuntimeArray %float", "OpTypeRuntimeArray %half"),
        ("OpTypeVector %half 2", "OpTypeVector %half 3"),
        ("OpFMul %half2", "OpFMul %float2"),
        ("OpFConvert %float2 %product", "OpFConvert %float2 %other"),
        ("OpCompositeExtract %float %wide 1", "OpCompositeExtract %float %wide 0"),
        ("OpFAdd %float %x", "OpFAdd %half %x"),
        ("OpFAdd %float %dot", "OpFAdd %float %other"),
    ],
)
def test_a_different_native_contract_does_not_earn_a_measurement(before, after):
    assert before in _ASSEMBLY
    assert (
        execution._half_reference(
            _RESULT, _ASSEMBLY.replace(before, after), (execution.inputs("fin"),)
        )
        is None
    )


def test_only_the_original_hlsl_grid_and_float_accumulator_are_eligible():
    data = execution.inputs("fin")
    for result in (
        replace(_RESULT, into="slang"),
        replace(_RESULT, reference="hlsl"),
        replace(_RESULT, feature=replace(_RESULT.feature, language="slang")),
        replace(_RESULT, feature=replace(_RESULT.feature, signature=None)),
    ):
        assert execution._half_reference(result, _ASSEMBLY, (data,)) is None
    data[execution.THREADS + 3] = np.inf
    assert execution._half_reference(_RESULT, _ASSEMBLY, (data,)) is None


def test_only_a_verified_native_dot_can_expose_a_wrong_translation(monkeypatch):
    if not lowering.can_lower("hlsl"):
        pytest.skip("requires DXC and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    source = probes.build(_RESULT.feature, "hlsl").source
    wide = source.replace("dot2add(a0, a1, a2)", "dot(float2(a0), float2(a1)) + a2")
    wrong = source.replace("fin[i + 4u]", "fin[i + 3u]")
    assert source != wide and source != wrong
    cases = [
        replace(_RESULT, sources=pair)
        for pair in [(source, source), (source, wide), (wrong, source), (wide, source)]
    ]
    (good, bad, failed, unchecked), used = execution.run(
        cases, "vulkan-lavapipe", workers=1
    )
    if not used:
        pytest.skip("no lavapipe runtime")
    assert good.runtime == "vulkan-lavapipe" and good.outcome == "supported"
    assert bad.runtime == good.runtime and bad.outcome == "wrong"
    assert "64 output words differ" in bad.detail
    assert failed.outcome == "supported" and not failed.runtime
    assert "the native dot2add wrote" in failed.unrun
    assert unchecked.outcome == "supported" and not unchecked.runtime
    assert "16-bit float" in unchecked.unrun
