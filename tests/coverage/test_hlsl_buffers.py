"""Repeatable HLSL buffer method checks for the SPIR-V execution path."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage.model import PAIR, Feature, Result
from tools.coverage.vulkan_buffers import buffer_probe


@pytest.mark.parametrize("direction,slot", [("input", 8), ("output", 2)])
@pytest.mark.parametrize("compare", [True, False])
def test_byte_exchanges_use_aligned_distinct_offsets(direction, slot, compare):
    method = "InterlockedCompareExchange" if compare else "InterlockedExchange"
    feature = Feature("hlsl", "method", f"RWByteAddressBuffer.{method}", None)
    row = Result(feature, direction, "supported")
    probe = buffer_probe(row)
    assert probe.slots(False) == (0, 8, 1)
    assert probe.slots(True) == (0, slot, 1)
    assert probe.threads == probe.out_count == 2
    assert probe.writable_inputs == (1,)
    source, buffer = probe.inputs()
    original = []
    writes = []
    for lane in range(probe.threads):
        offset = source[lane]
        assert offset % 4 == 0
        index = offset // 4
        assert index == lane + 1
        original.append(buffer[index])
        if not compare or buffer[index] == source[lane + 1]:
            buffer[index] = source[lane + (2 if compare else 1)]
            writes.append(lane)
    assert writes == ([0] if compare else [0, 1])
    words = np.array([*original, *buffer], np.uint32)
    assert probe.check_native(words)[0]
    for position in range(len(words)):
        changed = words.copy()
        changed[position] ^= 1
        assert not probe.check_native(changed)[0]
    assert not buffer_probe(replace(row, direction=PAIR, into="wgsl"))
    assert not buffer_probe(replace(row, reference="hlsl"))
    assert not buffer_probe(
        replace(row, feature=replace(feature, name=feature.name + "64"))
    )


@pytest.mark.parametrize(
    "owner,slot",
    [
        ("StructuredBuffer", 4),
        ("RWStructuredBuffer", 8),
        ("AppendStructuredBuffer", 8),
        ("ConsumeStructuredBuffer", 8),
    ],
)
@pytest.mark.parametrize("direction", ["input", "output", PAIR])
def test_dimensions_observe_both_element_count_and_stride(owner, slot, direction):
    feature = Feature("hlsl", "method", f"{owner}.GetDimensions", None)
    result = Result(
        feature, direction, "supported", into="wgsl" if direction == PAIR else ""
    )
    probe = buffer_probe(result)
    assert probe.slots(False) == (0, slot, 1)
    assert probe.slots(True) == (0, 2 if direction == "output" else slot, 1)
    assert probe.threads == 1 and probe.out_count == 2
    assert not probe.writable_inputs
    dummy, buffer = probe.inputs()
    count = len(buffer)
    stride = buffer.itemsize
    assert probe.check_native([count, stride])[0]
    assert not probe.check_native([len(dummy), stride])[0]
    assert not probe.check_native([buffer.nbytes, stride])[0]
    assert not probe.check_native([count, 1])[0]
    assert not probe.check_native([stride, count])[0]
    assert not buffer_probe(replace(result, direction=PAIR, into="rust"))
    assert not buffer_probe(replace(result, reference="wgsl"))
    assert not buffer_probe(
        replace(result, feature=replace(feature, name="Texture2D.GetDimensions"))
    )
