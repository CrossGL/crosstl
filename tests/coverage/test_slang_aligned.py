"""Reflection and readback controls for Slang's two aligned device-address probes."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import native
from tests.conformance.interface import InterfaceChanged
from tests.conformance.vulkan_addresses import word_interface
from tools.coverage import execution
from tools.coverage.features import slang
from tools.coverage.model import Result
from tools.coverage.storage_probes import buffer_probe

_DECLARATIONS = """
//@public:
[ForceInline]
T loadAligned<int alignment, T>(T* ptr);
[ForceInline]
void storeAligned<int alignment, T>(T* ptr, T value);
"""

# Only the instructions consulted by the host. No test dispatches a changed address.
_MODULE = """
OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %uniform DescriptorSet 0
OpDecorate %uniform Binding 0
OpDecorate %input DescriptorSet 0
OpDecorate %input Binding 1
OpDecorate %output DescriptorSet 0
OpDecorate %output Binding 2
OpDecorate %addressBlock Block
OpMemberDecorate %addressBlock 0 Offset 0
OpDecorate %inputBlock Block
OpMemberDecorate %inputBlock 0 Offset 0
OpDecorate %outputBlock Block
OpMemberDecorate %outputBlock 0 Offset 0
OpDecorate %pointer ArrayStride 4
OpDecorate %floats ArrayStride 4
OpDecorate %words ArrayStride 4
OpDecorate %unsigned ArrayStride 4
%int = OpTypeInt 32 1
%uint = OpTypeInt 32 0
%raw = OpTypeInt 64 0
%float = OpTypeFloat 32
%zero = OpConstant %int 0
%floats = OpTypeRuntimeArray %float
%words = OpTypeRuntimeArray %int
%unsigned = OpTypeRuntimeArray %uint
%pointer = OpTypePointer PhysicalStorageBuffer %int
%addressBlock = OpTypeStruct {address}
%inputBlock = OpTypeStruct {input}
%outputBlock = OpTypeStruct {output}
%addressType = OpTypePointer Uniform %addressBlock
%inputType = OpTypePointer StorageBuffer %inputBlock
%outputType = OpTypePointer StorageBuffer %outputBlock
%uniform = OpVariable %addressType Uniform
%input = OpVariable %inputType StorageBuffer
%output = OpVariable %outputType StorageBuffer
%field = OpTypePointer Uniform {address}
%base = OpAccessChain %field %uniform %zero
{access}
"""
_LOAD = _MODULE.format(
    address="%pointer",
    input="%floats",
    output="%words",
    access="%addr = OpLoad %pointer %base\n%result = OpLoad %int %addr Aligned 4",
)
_STORE = _MODULE.format(
    address="%raw",
    input="%words",
    output="%unsigned",
    access="%bits = OpLoad %raw %base\n%addr = OpConvertUToPtr %pointer %bits\nOpStore %addr %zero Aligned 4",
)


@pytest.mark.parametrize("name", ["loadAligned", "storeAligned"])
def test_only_the_core_int_access_gets_a_device_address(tmp_path, name):
    feature = next(f for f in slang.parse(_DECLARATIONS, "") if f.name == name)
    result = Result(feature, "input", "supported")
    probe = buffer_probe(result)
    assert probe and probe == buffer_probe(replace(result, direction="output"))
    assert not buffer_probe(result, via_spirv=False)
    assert not buffer_probe(replace(result, into="slang", direction="pair"))
    assert not buffer_probe(replace(result, reference="slang"))
    for different in (
        replace(feature, spelling=f"{name}<8>"),
        replace(feature, counterpart=None),
        replace(feature, signature=feature.counterpart),
        replace(feature, target="hlsl"),
    ):
        assert not buffer_probe(replace(result, feature=different))

    path = tmp_path / "probe.spvasm"
    path.touch()
    case = execution._case(
        "00000-native",
        path,
        "spirv",
        probe.inputs(),
        None,
        {},
        1,
        receiver=probe,
    )
    assert case.address_word == name.removesuffix("Aligned")
    assert case.threads == case.out_count == 1 and case.writable_inputs == (0,)
    address, data = case.input_buffers
    expected = np.append(np.uint32(0), address.copy())
    if name == "loadAligned":
        expected[0] = address[0]
    else:
        expected[1] = data[0]
    assert case.check(None, expected) == (True, {})
    for i in range(len(expected)):
        damaged = expected.copy()
        damaged[i] ^= 1
        assert not case.check(None, damaged)[0]


def test_the_uniform_contains_the_live_address_of_a_separate_allocation(
    tmp_path, monkeypatch
):
    path = tmp_path / "probe.spvasm"
    path.write_text(_LOAD)
    abi = word_interface(path, "load")
    assert abi["bindings"] == ("1.2", 1, 2)
    assert abi["constants"] == {"kind": "uniform-addresses", "slot": 0}
    seen = []
    monkeypatch.setattr(native, "_run_vulkan", lambda job, args, env: seen.append(args))
    job = dict(abi, directory=tmp_path, threads=1, binary="word.spv")
    native.execute_vulkan(job)
    assert seen[0][-4:] == [
        f"1.2:inout:{tmp_path / 'input.bin'}",
        f"1:inout:{tmp_path / 'input1.bin'}",
        f"2:inout:{tmp_path / 'output.bin'}",
        "0:uniform-addresses:-",
    ]
    with pytest.raises(ValueError, match="device-address"):
        native.execute_vulkan(dict(job, bindings=(1, "1.2", 2)))
    assert len(seen) == 1


@pytest.mark.parametrize(
    "before,after",
    [
        ("LocalSize 1", "LocalSize 2"),
        ("%uniform Binding 0", "%uniform Binding 2"),
        ("%input DescriptorSet 0", "%input DescriptorSet 1"),
        ("OpTypeInt 32 1", "OpTypeInt 32 0"),
        ("OpTypeInt 32 1", "OpTypeInt 64 1"),
        ("%addressBlock 0 Offset 0", "%addressBlock 0 Offset 8"),
        ("%words ArrayStride 4", "%words ArrayStride 8"),
        ("%inputBlock 0 Offset 0", "%inputBlock 0 Offset 4"),
        ("OpConstant %int 0", "OpConstant %int 1"),
        ("OpLoad %pointer %base", "OpConvertUToPtr %pointer %zero"),
        (
            "OpLoad %pointer %base",
            "OpLoad %pointer %base\n%next = OpCopyObject %pointer %addr",
        ),
        ("Aligned 4", "Aligned 8"),
        ("Aligned 4", "Aligned 4\nOpStore %addr %result Aligned 4"),
    ],
)
def test_rejects_unverified_addresses_before_dispatch(tmp_path, before, after):
    path = tmp_path / "probe.spvasm"
    assert before in _LOAD
    path.write_text(_LOAD.replace(before, after))
    with pytest.raises(InterfaceChanged):
        word_interface(path, "load")


def test_generated_store_requires_the_unmodified_uniform_uint64(tmp_path):
    path = tmp_path / "store.spvasm"
    # The emitted store takes an int payload and writes a uint result.
    text = _STORE
    path.write_text(text)
    assert word_interface(path, "store")["bindings"] == ("1.2", 1, 2)
    for changed in (
        text.replace("OpTypeInt 64 0", "OpTypeInt 32 0"),
        text.replace("OpTypeInt 64 0", "OpTypeInt 64 1"),
        text.replace("%bits = OpLoad %raw %base", "%bits = OpConstant %raw 0"),
        text.replace("%addr =", "%offset = OpIAdd %raw %bits %bits\n%addr =").replace(
            "OpConvertUToPtr %pointer %bits", "OpConvertUToPtr %pointer %offset"
        ),
    ):
        path.write_text(changed)
        with pytest.raises(InterfaceChanged):
            word_interface(path, "store")
