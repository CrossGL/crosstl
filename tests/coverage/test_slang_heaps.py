"""The Slang table checks bind live storage and require both native results."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tests.conformance import runner
from tests.conformance.interface import InterfaceChanged
from tests.conformance.vulkan_heaps import heap_interface
from tools.coverage import execution, features
from tools.coverage import runner as coverage
from tools.coverage.model import Feature, Param, Result, Signature, Type
from tools.coverage.storage_probes import buffer_probe

_VK = "vulkan-lavapipe"
_HANDLE = Type("", opaque="DescriptorHandle<StructuredBuffer<float>>")
_ROW = Result(
    Feature(
        "slang",
        "function",
        "nonuniform",
        Signature(_HANDLE, (Param(_HANDLE),)),
        group="hlsl",
        crossgl="nonuniform",
    ),
    "input",
    "supported",
    sources=(
        "RWStructuredBuffer<float> fin;",
        "RWStructuredBuffer<float> fin : register(u0);",
    ),
)

# The declarations and memory accesses inspected by the host. These fragments never reach a driver.
_MODULE = """
OpCapability RuntimeDescriptorArray
OpCapability StorageBufferArrayNonUniformIndexing
OpEntryPoint GLCompute %entry "main"
OpExecutionMode %entry LocalSize 1 1 1
OpDecorate %id BuiltIn GlobalInvocationId
OpDecorate %fin DescriptorSet 0
OpDecorate %fin Binding {fin}
OpDecorate %out DescriptorSet 0
OpDecorate %out Binding {out}
OpDecorate %arg DescriptorSet 0
OpDecorate %arg Binding {arg}
OpDecorate %heap DescriptorSet 1
OpDecorate %heap Binding 2
OpDecorate %heap NonWritable
OpDecorate %storage Block
OpMemberDecorate %storage 0 Offset 0
OpDecorate %u Block
OpMemberDecorate %u 0 Offset 0
OpDecorate %array ArrayStride 4
OpDecorate %read NonUniform
%float = OpTypeFloat 32
%uint = OpTypeInt 32 0
%pair = OpTypeVector %uint 2
%zero = OpConstant %uint 0
%array = OpTypeRuntimeArray %float
%storage = OpTypeStruct %array
%table = OpTypeRuntimeArray %storage
%u = OpTypeStruct %pair
%up = OpTypePointer Uniform %u
%tp = OpTypePointer StorageBuffer %table
%sp = OpTypePointer StorageBuffer %storage
%fin = OpVariable %sp StorageBuffer
%out = OpVariable %sp StorageBuffer
%heap = OpVariable %tp StorageBuffer
%arg = OpVariable %up Uniform
%thread = OpLoad %uint3 %id
%i = OpCompositeExtract %uint %thread 0
%address = OpAccessChain %up2 %arg %zero
%handle = OpLoad %pair %address
%index = OpCompositeExtract %uint %handle 0
%buffer = OpAccessChain %sp %heap %index
%read = OpAccessChain %fp %buffer %zero %zero
%write = OpAccessChain %fp %out %zero %i
%result = OpLoad %float %read
OpStore %write %result
"""
_NATIVE = _MODULE.format(fin=1, out=2, arg=0)
_OUTPUT = _MODULE.format(fin=0, out=1, arg=2)


def _run(monkeypatch, row, fault=None):
    monkeypatch.setattr(execution, "_kept", lambda _: None)
    monkeypatch.setattr(execution, "_can_lower", lambda _: True)
    monkeypatch.setattr(runner, "provision", lambda _: SimpleNamespace(available=True))
    monkeypatch.setattr(runner, "validate", lambda *a, **k: ([], {}))

    def lower(language, text, **kwargs):
        assert language == "slang"
        return (
            _OUTPUT if text == row.sources[1] and row.direction == "output" else _NATIVE
        )

    monkeypatch.setattr(execution, "as_spirv", lower)
    launches = []

    def dispatch(device, jobs, root):
        records = []
        for path in jobs:
            job = json.loads(path.read_text())
            folder = Path(job["directory"])
            index = len(launches)
            payload = np.fromfile(folder / "constants.bin", "<u4")
            assert tuple(payload) == ((0, 1), (1, 0))[index % 2]
            slot = job["constants"]["slot"]
            launches.append(slot)
            first = int(slot == 0)
            assert job["bindings"] == [first, "1.2[0]", "1.2[1]", first + 1]
            buffers = [np.fromfile(folder / f"input{i}.bin", "<u4") for i in (1, 2)]
            assert [b[0] for b in buffers] == [0x3F800001, 0xC0B80001]
            out = folder / "output.bin"
            words = np.fromfile(out, "<u4")
            words[:64] = buffers[payload[0]][0]
            if fault == (index, "bit"):
                words[63] ^= 1
            if fault == (index, "fixed"):
                words[:64] = buffers[0][0]
            if fault == (index, "guard"):
                words[64] ^= 1
            if fault == (index, "partial"):
                words = words[:63]
            words.tofile(out)
            records.append(
                {"status": "unavailable" if fault == (index, "absent") else "executed"}
            )
        return records

    monkeypatch.setattr(runner, "execute", dispatch)
    [result], _ = execution.run([row], _VK, workers=1)
    assert launches == (
        [0, 0, 0, 0] if row.direction == "input" else [0, 0, 2, 2]
    ), result
    return result


def test_a_table_cannot_override_the_single_lane_group(tmp_path):
    path = tmp_path / "probe.spvasm"
    path.write_text(_NATIVE)
    probe = buffer_probe(_ROW)
    case = execution._case(
        "test-native",
        path,
        "spirv",
        probe.inputs(),
        probe.constants(),
        {},
        1,
        receiver=probe,
    )
    cell = runner.prepare(
        replace(case, vulkan_local_size=(4, 2, 1)),
        "spirv",
        "reference",
        "strict",
        path,
        {"status": "reference"},
        environment="vulkan1.3",
        profile="cs_6_0",
    )
    assert cell.outcome == "harness-error"
    assert "2D" in cell.base["message"]


def test_only_the_validated_vulkan_host_can_run_the_table(tmp_path):
    selection = {"spirv": [(SimpleNamespace(id="other"), None)]}
    records, skipped = execution._execute(
        "slang", [(0, _ROW)], selection, tmp_path, True
    )
    assert not records
    assert "requires lavapipe" in skipped[0]


@pytest.mark.parametrize("direction", ["input", "output"])
def test_both_layouts_and_each_selector_must_match(monkeypatch, direction):
    row = replace(_ROW, direction=direction)
    clean = _run(monkeypatch, row)
    assert clean.runtime == _VK and clean.outcome == "supported"
    wrong = _run(monkeypatch, row, (3, "fixed"))
    assert wrong.runtime == _VK and wrong.outcome == "wrong"
    assert "word 64" in wrong.detail
    assert not buffer_probe(row, via_spirv=False)
    assert not buffer_probe(replace(row, into="slang", direction="pair"))
    assert not buffer_probe(replace(row, feature=replace(row.feature, signature=None)))
    assert not buffer_probe(
        replace(row, feature=replace(row.feature, spelling="other"))
    )


@pytest.mark.parametrize("index", range(4))
@pytest.mark.parametrize("fault", ["bit", "guard", "partial", "absent"])
def test_a_bad_source_never_becomes_a_translation_failure(monkeypatch, index, fault):
    result = _run(monkeypatch, _ROW, (index, fault))
    if index < 2 or fault == "absent":
        assert not result.runtime and result.unrun and result.outcome == "supported"
    else:
        assert result.runtime == _VK and result.outcome == "wrong"
        if fault == "bit":
            assert f"word {63 + (index % 2) * 64}" in result.detail
        else:
            # A successful launch with a damaged guard is evidence of a bad write.
            assert "writes outside its output buffer" in result.detail


@pytest.mark.parametrize(
    "old, new",
    [
        ("DescriptorSet 1", "DescriptorSet 2"),
        ("%heap Binding 2", "%heap Binding 3"),
        ("%arg Binding 0", "%arg Binding 1"),
        ("LocalSize 1", "LocalSize 2"),
        ("NonWritable", "NonReadable"),
        ("ArrayStride 4", "ArrayStride 8"),
        ("Offset 0", "Offset 4"),
        ("OpTypeFloat 32", "OpTypeFloat 16"),
        ("OpTypeInt 32 0", "OpTypeInt 32 1"),
        ("OpTypeVector %uint 2", "OpTypeVector %uint 4"),
        ("OpDecorate %read NonUniform", ""),
        ("%heap %index", "%heap %i"),
        ("%buffer %zero %zero", "%buffer %zero %index"),
        ("%out %zero %i", "%out %zero %index"),
        ("OpStore %write", "OpStore %address"),
        ("%result = OpLoad %float %read", "%result = OpConstant %float 1"),
        ("OpStore %write", "%copy = OpCopyObject %sp %buffer\nOpStore %write"),
        ("OpStore %write", "OpCopyMemory %read %write\nOpStore %write"),
    ],
)
def test_never_guess_a_buffer_or_unbounded_index(tmp_path, old, new):
    path = tmp_path / "probe.spvasm"
    path.write_text(_NATIVE)
    probe = buffer_probe(_ROW)
    case = execution._case(
        "test-native",
        path,
        "spirv",
        probe.inputs(),
        probe.constants(),
        {},
        1,
        receiver=probe,
    )
    assert heap_interface(path, case)["bindings"] == (1, "1.2[0]", "1.2[1]", 2)
    assert old in _NATIVE
    path.write_text(_NATIVE.replace(old, new))
    with pytest.raises(InterfaceChanged):
        heap_interface(path, case)


def test_explicit_indices_alternate_and_cannot_escape_the_two_descriptors(tmp_path):
    name = "getDescriptorFromExplicitHeapIndex"
    spelling = f"{name}<StructuredBuffer<float>>"
    signature = Signature(
        Type("", opaque="StructuredBuffer<float>"), (Param(Type("uint", (2,))),)
    )
    row = replace(
        _ROW,
        feature=replace(
            _ROW.feature,
            name=name,
            spelling=spelling,
            crossgl=spelling,
            signature=signature,
        ),
    )
    first = buffer_probe(row)
    second, constants = first.alternate(None)
    assert constants is first.constants() is None
    path = tmp_path / "probe.spvasm"
    path.write_text(_NATIVE)
    for i, probe in enumerate((first, second)):
        data = probe.inputs()
        assert list(data[0]) == [(j + i) % 2 for j in range(65)]
        result = np.array([0x3F800001, 0xC0B80001], dtype=np.uint32)[data[0][:-1]]
        assert probe.check_native(result)[0]
        result[63] ^= 1
        assert not probe.check_native(result)[0]
        data[0][64] = 2
        case = execution._case(
            "test-native", path, "spirv", data, None, {}, 1, receiver=probe
        )
        with pytest.raises(InterfaceChanged, match="65 zero/one"):
            heap_interface(path, case)


@pytest.mark.skipif(
    os.getenv("CROSSTL_COVERAGE_CHECK_SLANG_ADDRESSES") != "1",
    reason="requires the pinned Slang sources, compiler and lavapipe",
)
def test_live_slang_reads_from_each_side_of_the_table():
    names = {
        "getDescriptorFromExplicitHeapIndex",
        "getDescriptorFromDynamicResourceHeap",
        "defaultGetDescriptorFromHandle",
        "nonuniform",
    }
    selected = [f for f in features.load("slang", offline=True) if f.name in names]
    assert {f.name for f in selected} == names
    rows = coverage.run(
        [(f, side, "slang") for f in selected for side in ("input", "output")],
        workers=1,
    )
    measured, _ = execution.run(rows, _VK, workers=1)
    assert len(measured) == 8
    for result in measured:
        assert result.outcome == "supported" and result.runtime == _VK, result
