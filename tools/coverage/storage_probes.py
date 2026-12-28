"""Storage and observable effects of HLSL buffer methods on Vulkan and Direct3D.

An append writes zero to the ordinary result buffer even when it succeeds. Compare the
queue and counter too. One invocation makes the returned index deterministic.
Byte address writes use distinct aligned addresses and a guard word on either side.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from .model import DIRECTIONS, PAIR, Result

_APPEND = "AppendStructuredBuffer.Append"
_CONSUME = "ConsumeStructuredBuffer.Consume"
_INCREMENT = "RWStructuredBuffer.IncrementCounter"
_DECREMENT = "RWStructuredBuffer.DecrementCounter"
_DIMENSIONS = {
    "StructuredBuffer.GetDimensions": 4,
    "RWStructuredBuffer.GetDimensions": 8,
    "AppendStructuredBuffer.GetDimensions": 8,
    "ConsumeStructuredBuffer.GetDimensions": 8,
}
# DXC, WGSL and direct SPIR-V use the first free binding. Slang and GLSL
# put the counter immediately after the queue.
_COUNTER = {"glsl": 9, "slang": 9, "spirv": 2, "wgsl": 2}


@dataclass(frozen=True)
class CounterProbe:
    operation: str
    queue: int
    counter: int

    threads = out_count = 1
    writable_inputs = (1, 2)
    description = "the result, three queue elements, the counter and its guard"

    def slots(self, translated: bool) -> tuple[int, ...]:
        """Ordinary input, queue, counter and output in host order."""
        return (0, self.queue, self.counter, 1) if translated else (0, 8, 2, 1)

    def inputs(self):
        import numpy as np

        # Append uses the old index and consume uses the decremented index.
        # Guard both sides of index one and the next counter word.
        count = 2 if self.operation in (_CONSUME, _DECREMENT) else 1
        return (
            np.array([6.5, 1.5], np.float32),
            np.array([4.25, -0.5, 3.0], np.float32),
            np.array([count, 43], np.uint32),
        )

    def check_native(self, words):
        """A faulty reference cannot establish a result for the translation."""
        import numpy as np

        append = self.operation == _APPEND
        queue = np.array([4.25, 6.5 if append else -0.5, 3.0], np.float32).view(
            np.uint32
        )
        count = 1 if self.operation in (_CONSUME, _DECREMENT) else 2
        result = 0 if append else 1
        if self.operation == _CONSUME:
            result = queue[1]
        expected = np.array([result, *queue, count, 43], np.uint32)
        if not np.array_equal(words, expected):
            return False, {"reason": "unexpected native queue, counter or output"}
        return True, {}


@dataclass(frozen=True)
class ByteWriteProbe:
    """Input operands and the expected old and new words of a raw buffer write."""

    arguments: tuple[int, ...]
    before: tuple[int, ...]
    after: tuple[int, ...]
    results: tuple[int, ...] = (0,)
    signed: tuple[int, ...] = ()
    output: bool = False
    description = (
        "the results followed by the byte address buffer including both guards"
    )

    @property
    def threads(self) -> int:
        return len(self.results)

    @property
    def out_count(self) -> int:
        return len(self.results)

    @property
    def writable_inputs(self) -> tuple[int, ...]:
        return (2,) if self.signed else (1,)

    def slots(self, translated: bool) -> tuple[int, ...]:
        # Signed min and max read iin before uin. The generated receiver
        # follows the result buffer. The source and its round trip keep u8.
        result = 2 if self.signed else 1
        receiver = result + 1 if translated and self.output else 8
        return (*range(result), receiver, result)

    def inputs(self):
        import numpy as np

        ints = (np.array(self.signed, np.int32),) if self.signed else ()
        return (
            *ints,
            np.array(self.arguments, np.uint32),
            np.array([43, *self.before, 47], np.int32).view(np.uint32),
        )

    def check_native(self, words):
        import numpy as np

        expected = np.array([*self.results, 43, *self.after, 47], np.int32).view(
            np.uint32
        )
        if not np.array_equal(words, expected):
            return False, {"reason": "unexpected native result or byte address buffer"}
        return True, {}


# Each invocation reads successive arguments starting at its own index. The two
# conditional writes compare 8 at byte offset 4 (match) and 0x12345678 at 8 (miss).
_COMPARE = (4, 8, 0x12345678, 0xABCDEF01)
_WRITES = {
    "Store": ByteWriteProbe((4, 10), (12,), (10,)),
    "Store2": ByteWriteProbe((4, 10, 20), (12, 13), (10, 20)),
    "Store3": ByteWriteProbe((4, 10, 20, 30), (12, 13, 14), (10, 20, 30)),
    "Store4": ByteWriteProbe((4, 10, 20, 30, 40), (12, 13, 14, 15), (10, 20, 30, 40)),
    "InterlockedAdd": ByteWriteProbe((4, 10), (12,), (22,)),
    "InterlockedAnd": ByteWriteProbe((4, 10), (12,), (8,)),
    "InterlockedOr": ByteWriteProbe((4, 10), (12,), (14,)),
    "InterlockedXor": ByteWriteProbe((4, 10), (12,), (6,)),
    "InterlockedMin": ByteWriteProbe((4, 8), (13, -7), (-13, -7), (0, 0), (-13, 7)),
    "InterlockedMax": ByteWriteProbe((4, 8), (13, -7), (13, 7), (0, 0), (-13, 7)),
    "InterlockedExchange": ByteWriteProbe(
        (4, 8, 0x12345678), (13, 17), (8, 0x12345678), (13, 17)
    ),
    "InterlockedCompareExchange": ByteWriteProbe(
        _COMPARE, (8, 17), (0x12345678, 17), (8, 17)
    ),
    "InterlockedCompareStore": ByteWriteProbe(
        _COMPARE, (8, 17), (0x12345678, 17), (0, 0)
    ),
}


@dataclass(frozen=True)
class DimensionsProbe:
    receiver: int
    translated_receiver: int
    threads = 1
    out_count = 2
    writable_inputs = ()
    description = "the element count and stride in bytes"

    def slots(self, translated: bool) -> tuple[int, ...]:
        return (0, self.translated_receiver if translated else self.receiver, 1)

    def inputs(self):
        import numpy as np

        # Keep all lengths distinct so querying the dummy input or returning
        # the byte count instead of the element count cannot accidentally pass.
        return np.array([6.5, 1.5, 2.5], np.float32), np.arange(7, dtype=np.float32)

    def check_native(self, words):
        import numpy as np

        if not np.array_equal(words, [7, 4]):
            return False, {"reason": "unexpected native element count or stride"}
        return True, {}


BufferProbe = CounterProbe | ByteWriteProbe | DimensionsProbe


def buffer_probe(result: Result, *, via_spirv: bool = True) -> BufferProbe | None:
    """Use only HLSL probes with known methods and layouts on both ends."""
    feature = result.feature
    if feature.language != "hlsl" or feature.category != "method" or result.reference:
        return None
    name = feature.name
    if result.direction in DIRECTIONS and not result.into:
        owner, _, method = name.partition(".")
        if owner == "RWByteAddressBuffer" and method in _WRITES:
            return replace(_WRITES[method], output=result.direction == "output")
    # Direct3D creates counters and structured resource views itself. Only
    # Vulkan needs the explicit slots below for those methods.
    if not via_spirv:
        return None
    if name in _DIMENSIONS:
        slot = _DIMENSIONS[name]
        if result.direction == PAIR and result.into == "wgsl":
            return DimensionsProbe(slot, slot)
        if result.direction in DIRECTIONS and not result.into:
            return DimensionsProbe(slot, 2 if result.direction == "output" else slot)
        return None
    if (
        result.direction == PAIR
        and result.into in _COUNTER
        and name in (_APPEND, _INCREMENT)
    ):
        return CounterProbe(name, 8, _COUNTER[result.into])
    if result.direction in DIRECTIONS and not result.into:
        # A round trip preserves u8. The CrossGL output declares its receiver
        # after the two ordinary buffers, so DXC uses u3 for a counter.
        output = result.direction == "output"
        receiver = 2 if output else 8
        if name in (_APPEND, _CONSUME, _INCREMENT, _DECREMENT):
            return CounterProbe(name, receiver, 3 if output else 2)
    return None
