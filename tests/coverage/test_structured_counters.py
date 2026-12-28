"""Read the counter and queue even when the declared HLSL output stays unchanged."""

from dataclasses import replace

import numpy as np
import pytest

from tests.conformance import runner as harness
from tools.coverage import execution
from tools.coverage.model import PAIR, Feature, Result
from tools.coverage.structured_counters import CounterProbe

from .execution_cases import fake_harness

APPEND = "AppendStructuredBuffer.Append"
INCREMENT = "RWStructuredBuffer.IncrementCounter"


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


@pytest.mark.parametrize("name", [APPEND, INCREMENT])
@pytest.mark.parametrize("target,slot", [("glsl", 9), ("slang", 9), ("wgsl", 2)])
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


def test_only_known_matrix_layouts_get_writable_buffers():
    candidate = _result(APPEND, "glsl")
    assert CounterProbe.for_result(candidate)
    assert not CounterProbe.for_result(replace(candidate, reference="glsl"))
    assert not CounterProbe.for_result(replace(candidate, into=""))
    assert not CounterProbe.for_result(_result(APPEND, "rust"))
    assert not CounterProbe.for_result(
        _result("ConsumeStructuredBuffer.Consume", "glsl")
    )
