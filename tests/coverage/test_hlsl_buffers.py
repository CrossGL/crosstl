"""Repeatable HLSL buffer method checks for Vulkan and Direct3D."""

from dataclasses import replace

import numpy as np
import pytest

from tools.coverage.model import PAIR, Feature, Result
from tools.coverage.storage_probes import buffer_probe


@pytest.mark.parametrize(
    "owner,slot", [("ByteAddressBuffer", 4), ("RWByteAddressBuffer", 8)]
)
@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize("method", ["Load", "Load2", "Load3", "Load4", "GetDimensions"])
def test_raw_reads_require_the_correct_byte_address_and_width(
    owner, slot, direction, method
):
    feature = Feature("hlsl", "method", f"{owner}.{method}", None)
    row = Result(feature, direction, "supported")
    probe = buffer_probe(row)
    assert probe == buffer_probe(row, via_spirv=False)
    assert probe.slots(False) == (0, slot, 1)
    assert probe.slots(True) == (0, 2 if direction == "output" else slot, 1)
    assert probe.threads == 1 and not probe.writable_inputs
    assert not buffer_probe(replace(row, direction=PAIR, into="wgsl"))
    assert not buffer_probe(replace(row, reference="hlsl"))
    source, buffer = probe.inputs()
    if method == "GetDimensions":
        assert probe.out_count == 1
        assert probe.check_native([buffer.nbytes])[0]
        assert not probe.check_native([len(buffer)])[0]
        assert not probe.check_native([source.nbytes])[0]
        return
    width = int(method.removeprefix("Load") or 1)
    assert probe.out_count == width
    offset = int(source[0])
    assert offset > 0 and offset % 4 == 0 and offset + width <= len(buffer)
    index = offset // 4
    words = buffer[index : index + width]
    assert probe.check_native(words)[0]
    assert not probe.check_native(buffer[offset : offset + width])[0]
    assert not probe.check_native(buffer[index + 1 : index + width + 1])[0]
    for component in range(width):
        wrong = words.copy()
        wrong[component] ^= 1
        assert not probe.check_native(wrong)[0]


@pytest.mark.parametrize(
    "owner,slot", [("StructuredBuffer", 4), ("RWStructuredBuffer", 8)]
)
@pytest.mark.parametrize("direction", ["input", "output"])
def test_structured_load_checks_each_index_and_every_bit(owner, slot, direction):
    feature = Feature("hlsl", "method", f"{owner}.Load", None)
    row = Result(feature, direction, "supported")
    probe = buffer_probe(row)
    assert probe.slots(False) == (0, slot, 1)
    assert probe.slots(True) == (0, 2 if direction == "output" else slot, 1)
    assert not probe.writable_inputs
    indices, buffer = probe.inputs()
    assert indices.dtype == np.int32 and buffer.dtype == np.float32
    assert probe.threads == probe.out_count == len(indices) == len(buffer)
    assert sorted(indices) == list(range(len(buffer)))
    assert np.all(indices != np.arange(len(buffer)))
    assert len(np.unique(buffer)) == len(buffer)
    words = buffer[indices].view(np.uint32)
    assert probe.check_native(words)[0]
    assert not probe.check_native(buffer.view(np.uint32))[0]
    assert not probe.check_native(np.roll(words, 1))[0]
    assert not probe.check_native(words[:-1])[0]
    for lane in range(probe.threads):
        wrong = words.copy()
        wrong[lane] ^= 1
        assert not probe.check_native(wrong)[0]
    # Direct3D already creates its own structured resource views.
    assert not buffer_probe(row, via_spirv=False)
    assert not buffer_probe(replace(row, direction=PAIR, into="wgsl"))
    assert not buffer_probe(replace(row, reference="hlsl"))
    assert not buffer_probe(
        replace(row, feature=replace(feature, name=feature.name + "2"))
    )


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


@pytest.mark.parametrize(
    "method",
    [
        "Store",
        "Store2",
        "Store3",
        "Store4",
        "InterlockedAdd",
        "InterlockedAnd",
        "InterlockedOr",
        "InterlockedXor",
        "InterlockedCompareStore",
    ],
)
def test_unsigned_byte_writes_change_the_receiver_despite_constant_output(method):
    feature = Feature("hlsl", "method", f"RWByteAddressBuffer.{method}", None)
    probe = buffer_probe(Result(feature, "output", "supported"))
    assert probe.slots(False) == (0, 8, 1)
    assert probe.slots(True) == (0, 2, 1)
    assert probe.writable_inputs == (1,)
    source, buffer = probe.inputs()
    output = np.zeros(probe.out_count, dtype=np.uint32)
    assert not probe.check_native(np.concatenate((output, buffer)))[0]
    for lane in range(probe.threads):
        offset = source[lane]
        index = offset // 4
        assert offset % 4 == 0 and index == lane + 1
        value = source[lane + 1]
        if method.startswith("Store"):
            width = int(method.removeprefix("Store") or 1)
            buffer[index : index + width] = source[lane + 1 : lane + width + 1]
        elif method == "InterlockedCompareStore":
            if buffer[index] == value:
                buffer[index] = source[lane + 2]
        else:
            operation = {
                "InterlockedAdd": np.add,
                "InterlockedAnd": np.bitwise_and,
                "InterlockedOr": np.bitwise_or,
                "InterlockedXor": np.bitwise_xor,
            }[method]
            buffer[index] = operation(buffer[index], value)
    words = np.concatenate((output, buffer))
    assert probe.check_native(words)[0]
    for index in range(len(words)):
        broken = words.copy()
        broken[index] ^= 1
        assert not probe.check_native(broken)[0]


@pytest.mark.parametrize("direction", ["input", "output"])
@pytest.mark.parametrize(
    "method,operation", [("InterlockedMin", np.minimum), ("InterlockedMax", np.maximum)]
)
def test_signed_byte_writes_keep_signed_operands_and_sparse_slots(
    direction, method, operation
):
    feature = Feature("hlsl", "method", f"RWByteAddressBuffer.{method}", None)
    probe = buffer_probe(Result(feature, direction, "supported"))
    assert probe.slots(False) == (0, 1, 8, 2)
    assert probe.slots(True) == (0, 1, 3 if direction == "output" else 8, 2)
    assert probe.writable_inputs == (2,)
    assert probe.threads == probe.out_count == 2
    values, offsets, buffer = probe.inputs()
    indices = offsets // 4
    assert indices.tolist() == [1, 2]
    output = np.zeros(2, np.uint32)
    unsigned = buffer.copy()
    unsigned[indices] = operation(buffer[indices], values.view(np.uint32))
    assert not probe.check_native(np.concatenate((output, unsigned)))[0]
    signed = buffer.view(np.int32)
    signed[indices] = operation(signed[indices], values)
    assert probe.check_native(np.concatenate((output, buffer)))[0]
