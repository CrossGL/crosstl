"""Read the counter and queue even when the declared HLSL output stays unchanged."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import execution
from tools.coverage.model import PAIR, Feature, Result
from tools.coverage.storage_probes import buffer_probe

from .execution_cases import fake_harness

APPEND = "AppendStructuredBuffer.Append"
CONSUME = "ConsumeStructuredBuffer.Consume"
INCREMENT = "RWStructuredBuffer.IncrementCounter"
DECREMENT = "RWStructuredBuffer.DecrementCounter"


def _shader(counter):
    return f"""OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %fin Binding 0
OpDecorate %outp Binding 1
OpDecorate %obj Binding 8
OpDecorate %counter Binding {counter}
%float = OpTypeFloat 32
%array = OpTypeRuntimeArray %float
%queue = OpTypeStruct %array
%pointer = OpTypePointer StorageBuffer %queue
%obj = OpVariable %pointer StorageBuffer
"""


def _result(name, target):
    feature = Feature("hlsl", "method", name, None)
    return Result(
        feature, PAIR, "supported", sources=("fin", "translation"), into=target
    )


@pytest.mark.parametrize(
    "name,target,slot",
    [
        (name, target, slot)
        for name in (APPEND, INCREMENT)
        for target, slot in (
            ("gles", 9),
            ("glsl", 9),
            ("slang", 9),
            ("spirv", 2),
            ("wgsl", 2),
        )
    ]
    + [(APPEND, "rust", 2)],
)
def test_counter_matrix_preserves_every_word(monkeypatch, name, target, slot):
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(execution.lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(
        execution,
        "as_spirv",
        lambda lang, *_a, **_kw: _shader(2 if lang == "hlsl" else slot),
    )
    damage = ("none", "result", "queue", "counter", "guard", "reference")

    def dispatch(cases, *_args, **_kwargs):
        records = []
        for case in cases:
            index, role = case.id.split("-")
            fault = damage[int(index)]
            assert case.slots == (0, 8, 2 if role == "native" else slot, 1)
            assert case.writable_inputs == (1, 2)
            assert case.threads == case.group == case.out_count == 1
            source, queue, counter = (data.copy() for data in case.inputs)
            result = 0 if name == APPEND else int(counter[0])
            if name == APPEND:
                queue[counter[0]] = source[0]
            counter[0] += 1
            if role == "translated":
                if fault == "result":
                    # A different unsigned result, including 0x80000000 vs 0.
                    result ^= 0x80000000
                elif fault == "queue":
                    queue[1] += 1
                elif fault == "counter":
                    counter[0] += 1
                elif fault == "guard":
                    counter[1] += 1
            elif fault == "reference":
                queue[1] += 1
            words = np.array(
                [result, *queue.view(np.uint32), *counter], dtype=np.uint32
            )
            ok, _ = case.check(case.inputs, words)
            records.append(
                {
                    "case": case.id,
                    "runtime": "vulkan-lavapipe",
                    "outcome": "preserved" if ok else "diverged",
                }
            )
        return records

    monkeypatch.setattr(harness, "run_suite", dispatch)
    results, _ = execution.run([_result(name, target) for _ in damage], workers=1)
    assert results[0].outcome == "supported" and results[0].runtime
    for wrong in results[1:-1]:
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
        assert "counter and its guard" in wrong.detail
    assert not results[-1].runtime and "native probe" in results[-1].unrun


def _isolated_counter():
    return """OpEntryPoint GLCompute %main "main"
OpExecutionMode %main LocalSize 1 1 1
OpDecorate %outp Binding 1
OpDecorate %counter Binding 2
"""


def test_increment_compares_only_after_checking_the_complete_native_queue(monkeypatch):
    fake_harness(monkeypatch, "preserved", 0, "vulkan-lavapipe")
    monkeypatch.setattr(execution.lowering, "can_lower", lambda _: True)
    monkeypatch.setattr(
        execution,
        "as_spirv",
        lambda lang, *_a, **_kw: _shader(2) if lang == "hlsl" else _isolated_counter(),
    )
    # A missing write of the old index, a lost increment, damage to the second
    # counter word and an invalid source queue must all be observable.
    faults = ("none", "result", "counter", "guard", "native queue")

    def dispatch(cases, *_args, **_kwargs):
        records = []
        for case in cases:
            index, role = case.id.split("-")
            fault = faults[int(index)]
            if role == "native":
                assert case.slots == (0, 8, 2, 1) and case.writable_inputs == (1, 2)
                queue = case.inputs[1].copy()
                if fault == "native queue":
                    queue[0] += 1
                words = np.array([1, *queue.view(np.uint32), 2, 43], np.uint32)
            else:
                assert case.slots == (2, 1) and case.writable_inputs == (0,)
                assert len(case.inputs) == 1 and case.inputs[0].tolist() == [1, 43]
                words = np.array([1, 2, 43], np.uint32)
                if fault in faults[1:4]:
                    words[int(index) - 1] ^= np.uint32(0x80000000)
            ok, _ = case.check(case.inputs, words)
            records.append(
                {
                    "case": case.id,
                    "runtime": "vulkan-lavapipe",
                    "outcome": "preserved" if ok else "diverged",
                }
            )
        return records

    monkeypatch.setattr(harness, "run_suite", dispatch)
    results, _ = execution.run([_result(INCREMENT, "rust") for _ in faults], workers=1)
    assert results[0].outcome == "supported" and results[0].runtime
    for wrong in results[1:-1]:
        assert wrong.outcome == "wrong" and execution.DIVERGED in wrong.detail
    assert not results[-1].runtime and "native probe" in results[-1].unrun


@pytest.mark.parametrize(
    "shader",
    [
        _isolated_counter().replace("Binding 2", "Binding 3"),
        _isolated_counter().replace("Binding 1", "Binding 0"),
        _isolated_counter().replace("OpDecorate %counter Binding 2", ""),
        _shader(2),
    ],
)
def test_isolated_counter_requires_exact_result_and_counter_slots(tmp_path, shader):
    native, translated = tmp_path / "native", tmp_path / "translated"
    native.write_text(_shader(2))
    translated.write_text(shader)
    probe = buffer_probe(_result(INCREMENT, "rust"))
    assert execution.rebinding(
        "spirv",
        native,
        translated,
        False,
        input_count=3,
        translated_input_count=1,
        native_slots=probe.slots(False),
        translated_slots=probe.slots(True),
    )


def test_only_known_matrix_layouts_get_writable_buffers():
    candidate = _result(APPEND, "glsl")
    assert buffer_probe(candidate)
    assert not buffer_probe(replace(candidate, reference="glsl"))
    assert not buffer_probe(replace(candidate, into=""))
    assert not buffer_probe(_result(APPEND, "mojo"))
    assert not buffer_probe(_result(CONSUME, "rust"))
    assert not buffer_probe(_result(DECREMENT, "rust"))
    assert not buffer_probe(_result(CONSUME, "glsl"))
    assert not buffer_probe(_result(CONSUME, "gles"))
    assert not buffer_probe(_result(DECREMENT, "gles"))
    assert not buffer_probe(_result(APPEND, "gles"), via_spirv=False)
    assert not buffer_probe(replace(candidate, direction="input"))


@pytest.mark.parametrize(
    "direction,slots", [("input", (0, 8, 2, 1)), ("output", (0, 2, 3, 1))]
)
@pytest.mark.parametrize("name", [APPEND, CONSUME, INCREMENT, DECREMENT])
def test_row_counters_read_the_old_or_new_index(direction, slots, name):
    row = replace(_result(name, ""), direction=direction)
    probe = buffer_probe(row)
    assert probe.slots(False) == (0, 8, 2, 1)
    assert probe.slots(True) == slots
    source, queue, count = probe.inputs()
    if name in (APPEND, INCREMENT):
        index = count[0]
        count[0] += 1
        if name == APPEND:
            queue[index] = source[0]
        output = 0 if name == APPEND else index
    else:
        count[0] -= 1
        index = count[0]
        output = queue.view(np.uint32)[index] if name == CONSUME else index
    assert index == 1
    words = np.array([output, *queue.view(np.uint32), *count], np.uint32)
    assert probe.check_native(words)[0]
    for position in range(len(words)):
        broken = words.copy()
        broken[position] ^= 1
        assert not probe.check_native(broken)[0]
    assert not buffer_probe(replace(row, reference="hlsl"))


@pytest.mark.parametrize("name", [INCREMENT, "StructuredBuffer.GetDimensions"])
def test_only_direct_counter_operations_read_the_queue_back(name):
    row = replace(_result(name, ""), direction="input")
    record = {"runtime": "d3d12-warp", "outcome": "preserved"}
    words = np.array([1], np.uint32)
    if name == INCREMENT:
        probe = buffer_probe(row, via_spirv=False)
        _, queue, counter = probe.inputs()
        counter[0] += 1
        assert not probe.check_native(words)[0]
        words = np.concatenate((words, queue.view(np.uint32), counter))
        assert probe.check_native(words)[0]
    outputs = {"00000-native": words, "00000-translated": words.copy()}
    outputs["00000-translated"][0] += 1
    result = execution._judge(
        row, record, record, outputs, False, "", False, None, None, 0
    )
    assert result.outcome == "wrong"
    assert ("the counter and its guard" in result.detail) == (name == INCREMENT)
