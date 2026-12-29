"""Only measured Slang half2 results count on lavapipe."""

import math
import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type

from .execution_cases import fake_harness

_HALF2 = Type("half", (2,))
_FLOAT = Type("float")
_PAIRS = (Param(_HALF2), Param(_HALF2))
_DOT = Result(
    Feature(
        "slang",
        "function",
        "dot2add",
        Signature(_FLOAT, (*_PAIRS, Param(_FLOAT))),
        group="hlsl",
        crossgl="dot2add",
    ),
    "input",
    "supported",
)
_SIGN = Result(
    Feature(
        "slang",
        "function",
        "copysign_half",
        Signature(_HALF2, _PAIRS),
        group="hlsl",
        crossgl="copysign",
    ),
    "input",
    "supported",
)

_MODULE = """
OpDecorate %in Binding 0
OpDecorate %out Binding 1
%float = OpTypeFloat 32
%half = OpTypeFloat 16
%half2 = OpTypeVector %half 2
%float2 = OpTypeVector %float 2
%data = OpTypeRuntimeArray %float
%results = OpTypeRuntimeArray %float
%src = OpTypeStruct %data
%dst = OpTypeStruct %results
%src_ptr = OpTypePointer StorageBuffer %src
%dst_ptr = OpTypePointer StorageBuffer %dst
%in = OpVariable %src_ptr StorageBuffer
%out = OpVariable %dst_ptr StorageBuffer
%x = OpLoad %float %px
%y = OpLoad %float %py
%h = OpFConvert %half %x
%k = OpFConvert %half %y
%a = OpCompositeConstruct %half2 %h %k
%b = OpCompositeConstruct %half2 %k %h
"""
_DOT_ASM = _MODULE + """
%sum = OpDot %half %a %b
%wide = OpFConvert %float %sum
%result = OpFAdd %float %wide %acc
"""
_SIGN_ASM = (
    _MODULE.replace(
        "%results = OpTypeRuntimeArray %float", "%results = OpTypeRuntimeArray %float2"
    )
    + """
%signed = OpFunctionCall %half2 %sign %a %b
%result = OpFConvert %float2 %signed
"""
)


def _half(value):
    return struct.unpack("<e", struct.pack("<e", value))[0]


def _word(value):
    return struct.unpack("<I", struct.pack("<f", value))[0]


def test_slang_rounds_the_dot_before_adding_the_float_accumulator():
    src = execution.inputs("fin")
    original = src.copy()
    words, _, count, _ = execution._half_reference(_DOT, _DOT_ASM, (src,))
    assert count == execution.THREADS
    np.testing.assert_array_equal(src, original)
    distinguishes_dxc = False
    for i in range(count):
        a, b, c, d = map(_half, src[i : i + 4])
        summed = _half(a * c) + _half(b * d)
        acc = float(src[i + 4])
        assert words[i] == _word(_half(summed) + acc)
        distinguishes_dxc |= words[i] != _word(summed + acc)
    assert distinguishes_dxc
    assert np.all(words[count:] == execution._UNWRITTEN)


def test_both_magnitudes_and_both_signs_including_negative_zero():
    src = execution.inputs("fin")
    words, _, count, _ = execution._half_reference(_SIGN, _SIGN_ASM, (src,))
    assert count == execution.THREADS * 2
    assert tuple(words[:2]) == (0x80000000, 0)
    for i in range(execution.THREADS):
        for lane in (0, 1):
            j = i + lane
            assert words[2 * i + lane] == _word(
                math.copysign(_half(src[j]), _half(src[j + 2]))
            )
    assert np.all(words[count:] == execution._UNWRITTEN)


@pytest.mark.parametrize("result,assembly", [(_DOT, _DOT_ASM), (_SIGN, _SIGN_ASM)])
def test_a_different_layout_type_or_reference_cannot_establish_a_measurement(
    result, assembly
):
    data = execution.inputs("fin")
    for old, new in (
        ("Binding 0", "Binding 2"),
        ("%data = OpTypeRuntimeArray %float", "%data = OpTypeRuntimeArray %half"),
        ("%results = OpTypeRuntimeArray %float", "%results = OpTypeRuntimeArray %half"),
        ("OpTypeVector %half 2", "OpTypeVector %half 3"),
        ("OpFConvert %half %x", "OpFConvert %half %other"),
        ("%a %b", "%a %other"),
        ("OpFConvert %float", "OpFConvert %half"),
    ):
        assert old in assembly
        assert (
            execution._half_reference(result, assembly.replace(old, new), (data,))
            is None
        )
    for other in (
        replace(result, direction="pair", into="hlsl"),
        replace(result, reference="slang"),
        replace(result, feature=replace(result.feature, group="intrinsics")),
        replace(result, feature=replace(result.feature, signature=None)),
    ):
        assert execution._half_reference(other, assembly, (data,)) is None
    for source in (data[:-1], data.view(np.uint32), np.full_like(data, np.inf)):
        assert execution._half_reference(result, assembly, (source,)) is None
    np.testing.assert_array_equal(data, execution.inputs("fin"))


@pytest.mark.parametrize("result,asm", [(_SIGN, _SIGN_ASM), (_DOT, _DOT_ASM)])
def test_two_widened_modules_do_not_count_as_a_half_comparison(
    monkeypatch, result, asm
):
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(lowering, "can_lower", lambda _: True)
    wide = asm.replace("OpTypeFloat 16", "OpTypeFloat 32")
    monkeypatch.setattr(execution, "as_spirv", lambda *args, **kwargs: wide)
    row = replace(result, sources=("fin", "fin"))
    (unchecked,), _ = execution.run([row], "vulkan-lavapipe", workers=1)
    assert unchecked.outcome == "supported" and not unchecked.runtime
    assert "lacks a verified half conversion" in unchecked.unrun


@pytest.mark.parametrize("result", [_SIGN, _DOT])
def test_a_bad_translation_and_a_bad_native_reference_are_distinct(result, monkeypatch):
    if not lowering.can_lower("slang"):
        pytest.skip("requires slangc and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    good = probes.build(result.feature, "slang").source
    if result == _SIGN:
        # Only word zero changes, from negative zero to positive zero.
        bad = good.replace(
            "outp[i] =", "if (i == 0u) { outp[i] = float2(0.0); return; } outp[i] ="
        )
    else:
        bad = good.replace("fin[i + 4u]", "fin[i + 3u]")
    assert bad != good
    rows = [
        replace(result, sources=pair)
        for pair in ((good, good), (good, bad), (bad, good))
    ]
    (passed, wrong, unmeasured), used = execution.run(
        rows, "vulkan-lavapipe", workers=1
    )
    if not used:
        pytest.skip("no lavapipe runtime")
    assert passed.runtime == "vulkan-lavapipe" and passed.outcome == "supported"
    assert wrong.runtime == passed.runtime and wrong.outcome == "wrong"
    assert execution.DIVERGED in wrong.detail
    assert not unmeasured.runtime and unmeasured.outcome == "supported"
    assert f"the native {result.feature.name} wrote" in unmeasured.unrun
