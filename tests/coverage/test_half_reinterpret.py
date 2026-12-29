"""Only HLSL's gridded half2 bit reinterpretations have this exact Vulkan reference."""

import struct
from dataclasses import replace

import numpy as np
import pytest

from tools.coverage import execution, lowering, probes
from tools.coverage.model import Feature, Param, Result, Signature, Type

_TYPES = {"asfloat16": "half", "asint16": "int16", "asuint16": "uint16"}


def _result(name):
    signature = Signature(Type(_TYPES[name], (2,)), (Param(Type("half", (2,))),))
    return Result(
        Feature("hlsl", "function", name, signature, group="intrinsics", crossgl=name),
        "input",
        "supported",
    )


def _assembly(name):
    output, operation = {
        "asfloat16": ("float", "OpFConvert %out2 %value"),
        "asint16": ("int", "OpSConvert %out2 %bits"),
        "asuint16": ("uint", "OpUConvert %out2 %bits"),
    }[name]
    sign = int(name == "asint16")
    return f"""
OpDecorate %in Binding 0
OpDecorate %out Binding 1
%float = OpTypeFloat 32
%half = OpTypeFloat 16
%half2 = OpTypeVector %half 2
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%narrow = OpTypeInt 16 {sign}
%short2 = OpTypeVector %narrow 2
%out2 = OpTypeVector %{output} 2
%input = OpTypeRuntimeArray %float
%output = OpTypeRuntimeArray %out2
%a = OpTypeStruct %input
%b = OpTypeStruct %output
%pin = OpTypePointer StorageBuffer %a
%pout = OpTypePointer StorageBuffer %b
%in = OpVariable %pin StorageBuffer
%out = OpVariable %pout StorageBuffer
%value = OpCompositeConstruct %half2 %x %y
%bits = OpBitcast %short2 %value
%result = {operation}
"""


@pytest.mark.parametrize("name", _TYPES)
def test_both_lanes_preserve_the_truncated_bits_and_extension(name):
    values = execution.inputs("fin")
    values[:8] = [-4, 4, 1 / 256, -1 / 256, -0.0, -1 / 512, 0.999, -0.999]
    original = values.copy()
    words = execution._half_reinterpret(_result(name), _assembly(name), (values,))
    np.testing.assert_array_equal(original, values)
    for i in range(execution.THREADS):
        for lane in (0, 1):
            rounded = int(float(values[i + lane]) * 256) / 256
            bits = struct.pack("<e", rounded)
            if name == "asfloat16":
                bits = struct.pack("<f", struct.unpack("<e", bits)[0])
            expected = int.from_bytes(bits, "little", signed=name == "asint16")
            assert words[2 * i + lane] == expected & 0xFFFFFFFF
    assert np.all(words[2 * execution.THREADS :] == execution._UNWRITTEN)


@pytest.mark.parametrize(
    "before, after",
    [
        ("Binding 1", "Binding 2"),
        ("OpTypeRuntimeArray %float", "OpTypeRuntimeArray %uint"),
        ("OpTypeVector %half 2", "OpTypeVector %float 2"),
        ("OpTypeVector %int 2", "OpTypeVector %int 3"),
        ("OpTypeInt 16 1", "OpTypeInt 16 0"),
        ("OpTypeInt 32 1", "OpTypeInt 32 0"),
        ("OpBitcast", "OpConvertFToS"),
        ("OpSConvert", "OpUConvert"),
    ],
)
def test_unverified_module_keeps_its_compile_only_result(before, after):
    source = _assembly("asint16")
    assert before in source
    assert (
        execution._half_reference(
            _result("asint16"),
            source.replace(before, after),
            (execution.inputs("fin"),),
        )
        is None
    )


def test_ungridded_and_stand_in_inputs_have_no_reference():
    result = _result("asfloat16")
    source = _assembly("asfloat16")
    data = execution.inputs("fin")
    for changes in (
        {"language": "slang"},
        {"stage": "fragment"},
        {"group": "other"},
        {"signature": None},
        {"spelling": "different"},
    ):
        other = replace(result, feature=replace(result.feature, **changes))
        assert execution._half_reference(other, source, (data,)) is None
    assert (
        execution._half_reference(replace(result, reference="hlsl"), source, (data,))
        is None
    )
    for inputs in ((), (data, data), (data[:-1],), (data.view(np.uint32),)):
        assert execution._half_reference(result, source, inputs) is None
    for value in (4.5, -5, np.nan, np.inf):
        data[execution.THREADS] = value
        assert execution._half_reference(result, source, (data,)) is None


@pytest.mark.parametrize("name", _TYPES)
def test_only_a_verified_native_result_can_expose_a_wrong_translation(
    name, monkeypatch
):
    if not lowering.can_lower("hlsl"):
        pytest.skip("requires DXC and SPIR-V tools")
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    result = _result(name)
    source = probes.build(result.feature, "hlsl").source
    swapped = source.replace(")r;", ")r.yx;")
    assert swapped != source
    cases = [
        replace(result, sources=pair)
        for pair in [(source, source), (source, swapped), (swapped, source)]
    ]
    (good, wrong, failed), used = execution.run(cases, "vulkan-lavapipe", workers=1)
    if not used:
        pytest.skip("no lavapipe runtime")
    assert good.runtime == "vulkan-lavapipe" and good.outcome == "supported"
    assert wrong.runtime == good.runtime and wrong.outcome == "wrong"
    assert "128 output words differ" in wrong.detail
    assert not failed.runtime and failed.outcome == "supported"
    assert f"the native {name} wrote" in failed.unrun
