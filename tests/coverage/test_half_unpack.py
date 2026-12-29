"""Require the native Slang half unpack to preserve both lanes and all untouched words."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type

_FEATURE = Feature(
    "slang",
    "function",
    "unpackHalf2x16ToHalf",
    Signature(Type("half", (2,)), (Param(Type("uint")),)),
    crossgl="f16vec2(unpackHalf2x16({}))",
)
_RESULT = Result(_FEATURE, "input", "supported")
_ASSEMBLY = """
OpDecorate %in Binding 0
OpDecorate %out Binding 1
%std = OpExtInstImport "GLSL.std.450"
%uint = OpTypeInt 32 0
%float = OpTypeFloat 32
%half = OpTypeFloat 16
%float2 = OpTypeVector %float 2
%words = OpTypeRuntimeArray %uint
%pairs = OpTypeRuntimeArray %float2
%a = OpTypeStruct %words
%b = OpTypeStruct %pairs
%a_ptr = OpTypePointer StorageBuffer %a
%b_ptr = OpTypePointer StorageBuffer %b
%in = OpVariable %a_ptr StorageBuffer
%out = OpVariable %b_ptr StorageBuffer
%result = OpExtInst %float2 %std UnpackHalf2x16 %packed
"""


def test_each_position_gets_both_zero_signs_and_extreme_normals():
    data = execution.inputs("uin")
    original = data.copy()
    expected = execution._half_unpack(_RESULT, _ASSEMBLY, (data,))
    active = execution.THREADS
    low, high = data[:active] & 0xFFFF, data[:active] >> 16
    assert np.all(low != high)
    for column in (low, high):
        assert {0, 0x8000, 0x0400, 0x8400, 0x7BFF, 0xFBFF, 0x3BFF, 0x3C01} <= set(
            column
        )
    assert len(set(data[:active])) == active
    np.testing.assert_array_equal(data[active:], original[active:])
    # Independently expand each pair using the standard binary16 interchange format.
    for i, word in enumerate(data[:active]):
        lanes = struct.unpack("<ee", struct.pack("<I", word))
        values = struct.unpack("<II", struct.pack("<ff", *lanes))
        assert tuple(expected[2 * i : 2 * i + 2]) == values
    assert np.all(expected[2 * active :] == execution._UNWRITTEN)


@pytest.mark.parametrize(
    "before, after",
    [
        ("UnpackHalf2x16", "UnpackUnorm2x16"),
        ("GLSL.std.450", "other"),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpTypeVector %float 2", "OpTypeVector %float 4"),
        ("OpTypeRuntimeArray %float2", "OpTypeRuntimeArray %float"),
        ("OpExtInst %float2", "OpExtInst %float"),
    ],
)
def test_other_primitive_or_buffer_shapes_do_not_change_the_inputs(before, after):
    data = execution.inputs("uin")
    original = data.copy()
    assert (
        execution._half_unpack(_RESULT, _ASSEMBLY.replace(before, after), (data,))
        is None
    )
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize(
    "change",
    [
        {"language": "hlsl"},
        {"name": "unpackSnorm2x16ToHalf"},
        {"name": "unpackUnorm4x8ToHalf"},
        {"signature": None},
        {"stage": "fragment"},
    ],
)
def test_only_the_direct_slang_unpack_has_this_reference(change):
    other = replace(_RESULT, feature=replace(_FEATURE, **change))
    data = (execution.inputs("uin"),)
    assert execution._half_unpack(other, _ASSEMBLY, data) is None
    assert (
        execution._half_unpack(replace(_RESULT, reference="slang"), _ASSEMBLY, data)
        is None
    )


@pytest.mark.parametrize("index", [0, 1, 126, 127, 128, 1023])
def test_native_low_and_high_words_and_guards_are_checked(tmp_path, index):
    data = (execution.inputs("uin"),)
    reference = execution._half_reference(_RESULT, _ASSEMBLY, data)
    expected = reference[0]
    path = tmp_path / "probe.spvasm"
    path.write_text(_ASSEMBLY)
    case = execution._case(
        "00000-native",
        path,
        "spirv",
        data,
        None,
        {},
        1,
        word_reference=reference,
    )
    assert case.check(data, expected.copy())[0]
    assert not case.check(data, expected[:-1])[0]
    assert not case.check(data, expected[:, None])[0]
    assert not case.check(data, expected.view(np.int32))[0]
    broken = expected.copy()
    broken[index] ^= np.uint32(1)
    ok, details = case.check(data, broken)
    assert not ok and f"word {index}," in details["reason"]
    assert ("untouched padding" in details["reason"]) == (
        index >= 2 * execution.THREADS
    )


def test_native_and_translated_half_unpacks_are_judged_independently(monkeypatch):
    if not lowering.can_lower("slang"):
        pytest.skip("requires slangc and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    source = probes.build(_FEATURE, "slang").source
    swapped = source.replace("(float2)r;", "(float2)r.yx;")
    assert source != swapped
    probes_to_run = [
        replace(_RESULT, sources=pair)
        for pair in [(source, source), (source, swapped), (swapped, source)]
    ]
    (good, bad, unsupported), used = execution.run(
        probes_to_run, "vulkan-lavapipe", workers=1
    )
    if not used:
        pytest.skip("no lavapipe runtime")
    assert good.runtime == "vulkan-lavapipe" and good.outcome == "supported"
    assert bad.runtime == good.runtime and bad.outcome == "wrong"
    assert "128 output words differ" in bad.detail
    assert not unsupported.runtime and unsupported.outcome == "supported"
    assert "native half unpack" in unsupported.unrun
