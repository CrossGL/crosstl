"""Ordered mixed-type inputs, including readback of every input and the output guard."""

import json
import struct
import sys
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest

from . import native, runner, runtimes
from .cases import Case
from .interface import InterfaceChanged, interface
from .process import CommandResult

GLSL = """#version 450
layout(local_size_x = 1) in;
layout(std430, binding = 0) buffer B0 { float fin[]; };
layout(std430, binding = 1) buffer B1 { int iin[]; };
layout(std430, binding = 2) buffer B2 { float outp[]; };
void main() {
    uint i = gl_GlobalInvocationID.x;
    outp[i] = ldexp(fin[i], iin[i]);
}
"""
METAL = """#include <metal_stdlib>
using namespace metal;
kernel void probe(device float* fin [[buffer(0)]], device int* iin [[buffer(1)]],
                  device float* outp [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    outp[i] = ldexp(fin[i], iin[i]);
}
"""
SPIRV_INTERFACE = """OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %fin DescriptorSet 0
OpDecorate %fin Binding 0
OpDecorate %iin DescriptorSet 0
OpDecorate %iin Binding 1
OpDecorate %outp DescriptorSet 0
OpDecorate %outp Binding 2
"""
HLSL = """RWStructuredBuffer<float> fin : register(u0);
StructuredBuffer<int> iin : register(t1);
RWStructuredBuffer<float> outp : register(u2);
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    // ldexp, with the power of two built from its exponent bits so that no exp2 approximation enters.
    outp[i] = fin[i] * asfloat((iin[i] + 127) << 23);
}
"""
SOURCES = {
    "glsl": (".comp", GLSL),
    "metal": (".metal", METAL),
    "spirv": (".spvasm", SPIRV_INTERFACE),
    "hlsl": (".hlsl", HLSL),
}
# The text of each source that declares the storage slot 1.
SLOT_ONE = {
    "glsl": "binding = 1",
    "metal": "buffer(1)",
    "spirv": "Binding 1",
    "hlsl": "register(t1)",
}


def make_case(tmp_path, language="glsl", input_count=2):
    suffix, text = SOURCES[language]
    if input_count == 3:
        text = text.replace(
            "outp[i] = ldexp(fin[i], iin[i]);",
            "outp[i] = ldexp(fin[i], iin[i]) + float(uin[i]);",
        )
        if language == "metal":
            text = text.replace(
                "device float* outp [[buffer(2)]]",
                "device uint* uin [[buffer(2)]], device float* outp [[buffer(3)]]",
            )
        elif language == "glsl":
            text = text.replace(
                "layout(std430, binding = 2) buffer B2 { float outp[]; };",
                "layout(std430, binding = 2) buffer B2 { uint uin[]; };\nlayout(std430, binding = 3) buffer B3 { float outp[]; };",
            )
        elif language == "hlsl":
            text = text.replace(
                "outp[i] = fin[i] * asfloat((iin[i] + 127) << 23);",
                "outp[i] = fin[i] * asfloat((iin[i] + 127) << 23) + float(uin[i]);",
            ).replace(
                "RWStructuredBuffer<float> outp : register(u2);",
                "RWStructuredBuffer<uint> uin : register(u2);\nRWStructuredBuffer<float> outp : register(u3);",
            )
    path = tmp_path / ("probe" + suffix)
    path.write_text(text)
    return Case(
        id="mixed-inputs",
        cls="harness",
        title="Scale floats by integer exponents",
        rule="ldexp",
        inputs=(
            np.array([0.5, -2, 3, 4], np.float32),
            np.array([1, 2, -1, 0], np.int32),
        )
        + ((np.arange(4, dtype=np.uint32),) if input_count == 3 else ()),
        out_dtype=np.float32,
        oracle=lambda data: np.ldexp(*data[:2])
        + (data[2].astype(np.float32) if len(data) == 3 else 0),
        threads=4,
        group=1,
        src=path,
        lang=language,
    )


def staged(tmp_path, runtime="opengl-llvmpipe", count=2):
    case = make_case(tmp_path, input_count=count)
    cell = runner.Cell(case, "glsl", "strict", tmp_path, {})
    cell.artifact, cell.binary = case.src, tmp_path / "probe.spv"
    cell.abi = {
        "entry": "main",
        "group": (1, 1, 1),
        "bindings": tuple(range(count + 1)),
        "constants": None,
    }
    path, size = runner.stage(cell, runtimes.RUNTIMES[runtime])
    return cell, path, size


def test_case_keeps_single_array_and_sequence_oracles(tmp_path):
    case = make_case(tmp_path)
    assert case.out_count == 4
    np.testing.assert_array_equal(case.expected(), [1, -8, 1.5, 4])
    listed = replace(case, inputs=list(case.inputs))
    np.testing.assert_array_equal(listed.expected(), case.expected())
    single = replace(case, inputs=case.inputs[0], oracle=lambda data: data * 2)
    assert single.input_buffers == (single.inputs,)
    np.testing.assert_array_equal(single.expected(), single.inputs * 2)
    for invalid in ((), [], [1, 2]):
        with pytest.raises(ValueError, match="non-empty sequence of arrays"):
            replace(case, inputs=invalid)


@pytest.mark.parametrize("language", SOURCES)
def test_interfaces_require_the_exact_number_of_storage_slots(tmp_path, language):
    case = make_case(tmp_path, language)
    assert interface(case.src, language, 1, input_count=2)["bindings"] == (0, 1, 2)
    for count in (1, 3):
        # HLSL reads a buffer past the contract's registers as another resource of the kernel
        # (:mod:`.directx_resources`), so with one input its second input stands where the output belongs.
        expected = "UAV u1" if language == "hlsl" and count == 1 else "slots"
        with pytest.raises(InterfaceChanged, match=expected):
            interface(case.src, language, 1, input_count=count)
    suffix, text = SOURCES[language]
    old = SLOT_ONE[language]
    for slot in (0, 3):
        case.src.write_text(text.replace(old, old.replace("1", str(slot))))
        with pytest.raises(InterfaceChanged, match="slots"):
            interface(case.src, language, 1, input_count=2)


@pytest.mark.parametrize("count", [2, 3])
def test_hlsl_inputs_keep_their_registers_and_the_output_is_the_last_uav(
    tmp_path, count
):
    case = make_case(tmp_path, "hlsl", count)
    found = interface(case.src, "hlsl", 1, input_count=count)
    names = ["fin", "iin", "uin"][:count] + ["outp"]
    registers = ["u0", "t1", "u2"][:count] + [f"u{count}"]
    assert [resource["name"] for resource in found["resources"]] == names
    assert [resource["register"] for resource in found["resources"]] == registers
    # The output is written, so it must be a UAV; an SRV at its slot is a different interface.
    read_only = case.src.read_text().replace(
        f"RWStructuredBuffer<float> outp : register(u{count})",
        f"StructuredBuffer<float> outp : register(t{count})",
    )
    case.src.write_text(read_only)
    with pytest.raises(InterfaceChanged, match=f"UAV u{count}"):
        interface(case.src, "hlsl", 1, input_count=count)


@pytest.mark.parametrize("count", [0, -1, True, 1.5])
def test_interface_rejects_invalid_input_counts(tmp_path, count):
    case = make_case(tmp_path)
    with pytest.raises(InterfaceChanged, match="positive input-buffer count"):
        interface(case.src, "glsl", 1, input_count=count)


def test_omitted_input_still_requires_the_original_output_slot(tmp_path):
    shader = tmp_path / "probe.spvasm"
    program = """OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %outp DescriptorSet 0
OpDecorate %outp Binding 1
"""
    shader.write_text(program)
    with pytest.raises(InterfaceChanged, match="SPIR-V binding"):
        interface(shader, "spirv", 1)
    assert interface(shader, "spirv", 1, omitted_input=True)["bindings"] == (0, 1)
    for target, count in (("glsl", 1), ("spirv", 2)):
        with pytest.raises(InterfaceChanged, match="single SPIR-V input"):
            interface(shader, target, 1, input_count=count, omitted_input=True)
    shader.write_text(program.replace("Binding 1", "Binding 2"))
    with pytest.raises(InterfaceChanged, match="SPIR-V binding"):
        interface(shader, "spirv", 1, omitted_input=True)
    shader.write_text(program + "OpDecorate %image Binding 0\n")
    with pytest.raises(InterfaceChanged, match="binding 0 must be vacant"):
        interface(shader, "spirv", 1, omitted_input=True)


def test_constants_do_not_replace_a_storage_binding(tmp_path):
    case = make_case(tmp_path, "metal")
    text = METAL.replace("uint i [[", "constant uint& scale [[buffer(3)]], uint i [[")
    case.src.write_text(text)
    assert (
        interface(case.src, "metal", 1, True, input_count=2)["constants"]["slot"] == 3
    )
    for slot in (0, 1, 2):
        case.src.write_text(text.replace("buffer(3)", f"buffer({slot})"))
        with pytest.raises(InterfaceChanged, match="shares a storage-buffer"):
            interface(case.src, "metal", 1, True, input_count=2)
    case = make_case(tmp_path, "spirv")
    block = """OpDecorate %constants DescriptorSet 0
OpDecorate %constants Binding 3
OpDecorate %block Block
%ptr = OpTypePointer Uniform %block
%constants = OpVariable %ptr Uniform
"""
    case.src.write_text(SPIRV_INTERFACE + block)
    assert (
        interface(case.src, "spirv", 1, True, input_count=2)["constants"]["slot"] == 3
    )
    case.src.write_text(SPIRV_INTERFACE + block.replace("Binding 3", "Binding 2"))
    with pytest.raises(InterfaceChanged, match="shares a storage-buffer"):
        interface(case.src, "spirv", 1, True, input_count=2)
    # OpenGL uniform blocks have their own binding namespace.
    case = make_case(tmp_path)
    case.src.write_text(
        GLSL + "layout(std140, binding = 2) uniform C { uint scale; };\n"
    )
    assert interface(case.src, "glsl", 1, True, input_count=2)["constants"]["slot"] == 2


@pytest.mark.parametrize(
    "corrupt", [None, "input.bin", "input1.bin", "input2.bin", "output.bin"]
)
def test_stage_and_evaluate_check_every_buffer(tmp_path, corrupt):
    cell, path, size = staged(tmp_path, count=3)
    job = json.loads(path.read_text())
    assert job["bindings"] == [0, 1, 2, 3]
    for filename, data in zip(native.buffer_files(3), cell.case.input_buffers):
        assert (path.parent / filename).read_bytes() == data.tobytes()
    output = path.parent / "output.bin"
    output.write_bytes(cell.case.expected().tobytes() + output.read_bytes()[size:])
    if corrupt:
        target = path.parent / corrupt
        data = bytearray(target.read_bytes())
        data[-1] ^= 1
        target.write_bytes(data)
    result = runner.evaluate(cell, path, size, {"status": "executed"})
    assert result["outcome"] == ("memory-corruption" if corrupt else "preserved")
    assert result["inputUnchanged"] == (corrupt in (None, "output.bin"))
    assert result["outputGuardIntact"] == (corrupt != "output.bin")


def test_writable_inputs_are_results_and_other_inputs_stay_protected(tmp_path):
    cell, path, size = staged(tmp_path, count=3)
    expected = cell.case.expected().tobytes()
    output = path.parent / "output.bin"
    output.write_bytes(expected + output.read_bytes()[size:])
    queue = path.parent / "input1.bin"
    counter = path.parent / "input2.bin"
    queue.write_bytes(struct.pack("=4i", 10, 20, 30, 40))
    counter.write_bytes(struct.pack("=4I", 1, 2, 3, 4))
    readback = expected + queue.read_bytes() + counter.read_bytes()
    cell.case = replace(
        cell.case,
        check=lambda _, words: (words.tobytes() == readback, {}),
        writable_inputs=(1, 2),
    )

    def evaluate():
        return runner.evaluate(cell, path, size, {"status": "executed"})

    good = evaluate()
    assert good["outcome"] == "preserved" and good["writableInputs"] == [1, 2]
    counter.write_bytes(struct.pack("=4I", 2, 2, 3, 4))
    wrong = evaluate()
    assert wrong["outcome"] == "diverged"
    assert good["outputSHA256"] != wrong["outputSHA256"]
    (path.parent / "input.bin").write_bytes(bytes(size))
    assert evaluate()["outcome"] == "memory-corruption"
    (path.parent / "input.bin").write_bytes(cell.case.input_buffers[0].tobytes())
    queue.write_bytes(b"")
    assert evaluate()["outcome"] == "memory-corruption"


def test_only_checked_buffers_can_be_writable(tmp_path):
    case = make_case(tmp_path)
    with pytest.raises(ValueError, match="Writable inputs"):
        replace(case, writable_inputs=(1,))
    with pytest.raises(ValueError, match="Writable inputs"):
        replace(
            case, writable_inputs=(1,), omitted_input=True, check=lambda *_: (True, {})
        )
    for indices in ((1, 1), (1, 0), (-1,), (2,), (True,)):
        with pytest.raises(ValueError, match="Writable inputs"):
            replace(case, writable_inputs=indices, check=lambda *_: (True, {}))


def test_writable_buffers_require_whole_workgroups(tmp_path):
    case = make_case(tmp_path)
    case.src.write_text(
        case.src.read_text().replace("local_size_x = 1", "local_size_x = 2")
    )
    case = replace(case, threads=1, writable_inputs=(1,), check=lambda *_: (True, {}))
    cell = runner.prepare(
        case,
        "glsl",
        "reference",
        "strict",
        case.src,
        {"status": "reference"},
        environment="vulkan1.1",
        profile="test",
    )
    assert cell.outcome == "harness-error"
    assert "whole workgroups" in cell.base["message"]


def test_prepare_passes_the_input_count_and_hashes_ordered_buffers(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(runner, "validate", lambda *args, **kwargs: ([], {}))
    case = make_case(tmp_path)

    def prepare(case, config):
        return runner.prepare(
            case,
            "glsl",
            "reference",
            config,
            case.src,
            {"status": "reference"},
            environment="vulkan1.1",
            profile="test",
        )

    original = prepare(case, "original")
    assert original.outcome is None and original.abi["bindings"] == (0, 1, 2)
    changed = replace(case, inputs=(case.inputs[0], case.inputs[1] + 1))
    swapped = replace(case, inputs=case.inputs[::-1])
    # Identical concatenated bytes with different buffer boundaries must not share a hash.
    joined = np.concatenate([data.view(np.uint8) for data in case.inputs])
    split = replace(case, inputs=(joined[:4], joined[4:]))
    hashes = {original.base["inputSHA256"]}
    for index, other in enumerate((changed, swapped, split)):
        hashes.add(prepare(other, f"changed{index}").base["inputSHA256"])
    assert len(hashes) == 4
    single = replace(case, inputs=case.inputs[0])
    assert prepare(single, "single").base["inputSHA256"] == runner.digest(
        single.inputs.tobytes()
    )


@pytest.mark.parametrize("count", [1, 2, 3])
def test_vulkan_passes_all_storage_files_and_constants(tmp_path, monkeypatch, count):
    files = native.buffer_files(count)
    (tmp_path / native.CONSTANTS).write_bytes(bytes(16))
    seen = []

    def vkrun(args, **kwargs):
        seen.append(args)
        return CommandResult(
            tuple(args),
            "accepted",
            0,
            "ok gpu_ns=1\ndriver=llvmpipe\ndevice=llvmpipe\n",
        )

    monkeypatch.setattr(native, "run", vkrun)
    job = dict(
        directory=str(tmp_path),
        bindings=list(range(count + 1)),
        binary="probe.spv",
        entry="main",
        threads=4,
        group=(1, 1, 1),
        runtime="vulkan-lavapipe",
    )
    for block in (
        None,
        {"slot": count + 1, "kind": "uniform"},
        {"slot": None, "kind": "push"},
    ):
        native.execute_vulkan(dict(job, constants=block))
        assert seen[-1][6 : 6 + len(files)] == [
            f"{slot}:inout:{tmp_path / filename}" for slot, filename in enumerate(files)
        ]
        if block:
            prefix = "push" if block["kind"] == "push" else f"{count + 1}:uniform"
            assert seen[-1][-1] == f"{prefix}:{tmp_path / native.CONSTANTS}"
    # A constants block in another descriptor set names the set before the binding.
    native.execute_vulkan(dict(job, constants={"slot": 2, "set": 3, "kind": "uniform"}))
    assert seen[-1][-1] == f"3.2:uniform:{tmp_path / native.CONSTANTS}"


def test_opengl_binds_and_reads_back_all_buffers(tmp_path, monkeypatch):
    cell, path, _ = staged(tmp_path, count=3)
    job = json.loads(path.read_text())
    context = MagicMock()
    context.info = {"GL_RENDERER": "llvmpipe", "GL_VERSION": "4.5"}
    buffers = []

    def buffer(data):
        value = MagicMock()
        value.read.return_value = data + b"changed"
        buffers.append(value)
        return value

    context.buffer.side_effect = buffer
    monkeypatch.setitem(
        sys.modules,
        "moderngl",
        SimpleNamespace(
            create_standalone_context=lambda **kwargs: context, Error=RuntimeError
        ),
    )
    native.execute_opengl(job)
    assert len(buffers) == 4
    for slot, (buffer, filename) in enumerate(zip(buffers, native.buffer_files(3))):
        buffer.bind_to_storage_buffer.assert_called_once_with(slot)
        buffer.read.assert_called_once_with()
        buffer.release.assert_called_once_with()
        assert (path.parent / filename).read_bytes().endswith(b"changed")
    context.compute_shader.return_value.run.assert_called_once_with(group_x=4)
    context.release.assert_called_once_with()


def test_metal_binds_and_reads_back_all_buffers(tmp_path, monkeypatch):
    cell, path, _ = staged(tmp_path, "metal-apple", count=3)
    job = json.loads(path.read_text())
    job["sizes"] = [{"slot": 7, "of": 1, "unit": 4}]
    device = MagicMock()
    device.name.return_value = "Apple test"
    device.newLibraryWithSource_options_error_.return_value = (MagicMock(), None)
    pipeline = MagicMock()
    pipeline.maxTotalThreadsPerThreadgroup.return_value = 64
    device.newComputePipelineStateWithFunction_error_.return_value = (pipeline, None)
    command = device.newCommandQueue.return_value.commandBuffer.return_value
    command.error.return_value = None
    buffers, uploads = [], []

    def buffer(data, length, options):
        value = MagicMock()
        value.length.return_value = length
        value.contents.return_value.as_buffer.return_value = data + b"changed"
        buffers.append(value)
        uploads.append(data)
        return value

    device.newBufferWithBytes_length_options_.side_effect = buffer
    metal = MagicMock()
    metal.MTLCreateSystemDefaultDevice.return_value = device
    monkeypatch.setitem(sys.modules, "Metal", metal)
    native.execute_metal(job)
    encoder = command.computeCommandEncoder.return_value
    size, stored = buffers.pop(), uploads.pop()
    encoder.setBuffer_offset_atIndex_.assert_any_call(size, 0, 7)
    assert stored == struct.pack("<I", len(uploads[1]) // 4)
    assert len(buffers) + 1 == encoder.setBuffer_offset_atIndex_.call_count == 5
    for slot, (buffer, filename) in enumerate(zip(buffers, native.buffer_files(3))):
        encoder.setBuffer_offset_atIndex_.assert_any_call(buffer, 0, slot)
        assert (path.parent / filename).read_bytes().endswith(b"changed")


# The text of each source that spells a storage slot, and the output-first ABI some kernels fix: the output at
# slot 0, then the inputs in order.
SLOT_SPELLINGS = {
    "glsl": r"(binding = )(\d)",
    "metal": r"(buffer\()(\d)",
    "spirv": r"(Binding )(\d)",
    "hlsl": r"(register\([tu])(\d)",
}
OUTPUT_FIRST = {0: 1, 1: 2, 2: 0}


def renumbered(tmp_path, language, mapping):
    """``make_case``'s two-input source with every storage slot moved as ``mapping`` says."""
    import re

    case = make_case(tmp_path, language)
    case.src.write_text(
        re.sub(
            SLOT_SPELLINGS[language],
            lambda match: match.group(1) + str(mapping[int(match.group(2))]),
            case.src.read_text(),
        )
    )
    return case


@pytest.mark.parametrize("language", SOURCES)
def test_interfaces_keep_the_order_of_given_slots(tmp_path, language):
    case = renumbered(tmp_path, language, OUTPUT_FIRST)
    found = interface(case.src, language, 1, input_count=2, slots=(1, 2, 0))
    assert found["bindings"] == (1, 2, 0)
    if language == "hlsl":
        assert [item["name"] for item in found["resources"]] == ["fin", "iin", "outp"]
        assert [item["register"] for item in found["resources"]] == ["u1", "t2", "u0"]
        # The default contract takes the last slot for the output, which is an SRV here.
        with pytest.raises(InterfaceChanged, match="UAV u2"):
            interface(case.src, language, 1, input_count=2)
    for slots in ((1, 2, 3), (0, 1, 3), (1, 2)):
        with pytest.raises(InterfaceChanged, match="slots"):
            interface(case.src, language, 1, input_count=2, slots=slots)


@pytest.mark.parametrize("slots", [(0, 0, 1), (-1, 0, 1), (True, 0, 1), (0, 1.0, 2)])
def test_interface_rejects_invalid_slots(tmp_path, slots):
    case = make_case(tmp_path)
    with pytest.raises(InterfaceChanged, match="distinct non-negative storage slots"):
        interface(case.src, "glsl", 1, input_count=2, slots=slots)
    with pytest.raises(ValueError, match="Case slots"):
        replace(case, slots=slots)
    with pytest.raises(ValueError, match="Case slots"):
        replace(case, slots=(0, 1))


def test_metal_constants_may_take_a_slot_outside_the_given_storage_slots(tmp_path):
    case = renumbered(tmp_path, "metal", {0: 4, 1: 5, 2: 6})
    text = case.src.read_text().replace(
        "uint i [[", "constant uint& scale [[buffer(0)]], uint i [["
    )
    case.src.write_text(text)
    # Under the default contract, buffer index 0 belongs to the first input.
    with pytest.raises(InterfaceChanged, match="shares a storage-buffer"):
        interface(case.src, "metal", 1, True, input_count=2)
    found = interface(case.src, "metal", 1, True, input_count=2, slots=(4, 5, 6))
    assert found["bindings"] == (4, 5, 6) and found["constants"]["slot"] == 0
    case.src.write_text(text.replace("buffer(0)]], uint", "buffer(6)]], uint"))
    with pytest.raises(InterfaceChanged, match="shares a storage-buffer"):
        interface(case.src, "metal", 1, True, input_count=2, slots=(4, 5, 6))


def test_prepare_passes_the_case_slots(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "validate", lambda *args, **kwargs: ([], {}))
    case = replace(renumbered(tmp_path, "glsl", OUTPUT_FIRST), slots=[1, 2, 0])
    assert case.slots == (1, 2, 0)
    cell = runner.prepare(
        case,
        "glsl",
        "reference",
        "slots",
        case.src,
        {"status": "reference"},
        environment="vulkan1.1",
        profile="test",
    )
    assert cell.outcome is None and cell.abi["bindings"] == (1, 2, 0)
    unmapped = runner.prepare(
        replace(case, slots=(0, 1, 3)),
        "glsl",
        "reference",
        "unmapped",
        case.src,
        {"status": "reference"},
        environment="vulkan1.1",
        profile="test",
    )
    assert unmapped.outcome == "harness-error"


def test_metal_binds_buffers_at_the_given_slots(tmp_path, monkeypatch):
    cell, path, _ = staged(tmp_path, "metal-apple", count=2)
    job = json.loads(path.read_text())
    job["bindings"] = [1, 2, 0]
    device = MagicMock()
    device.name.return_value = "Apple test"
    device.newLibraryWithSource_options_error_.return_value = (MagicMock(), None)
    pipeline = MagicMock()
    pipeline.maxTotalThreadsPerThreadgroup.return_value = 64
    device.newComputePipelineStateWithFunction_error_.return_value = (pipeline, None)
    command = device.newCommandQueue.return_value.commandBuffer.return_value
    command.error.return_value = None
    buffers = []

    def buffer(data, length, options):
        value = MagicMock()
        value.length.return_value = length
        value.contents.return_value.as_buffer.return_value = data
        buffers.append(value)
        return value

    device.newBufferWithBytes_length_options_.side_effect = buffer
    metal = MagicMock()
    metal.MTLCreateSystemDefaultDevice.return_value = device
    monkeypatch.setitem(sys.modules, "Metal", metal)
    native.execute_metal(job)
    encoder = command.computeCommandEncoder.return_value
    assert len(buffers) == 3
    for slot, buffer in zip((1, 2, 0), buffers):
        encoder.setBuffer_offset_atIndex_.assert_any_call(buffer, 0, slot)
