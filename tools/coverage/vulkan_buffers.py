"""Storage and observable effects of HLSL buffer methods on Vulkan.

An append writes zero to the ordinary result buffer even when it succeeds. Compare the
queue and counter too. One invocation makes the returned index deterministic.
Byte address exchanges use distinct aligned addresses to avoid interleaving writes.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import DIRECTIONS, PAIR, Result

_APPEND = "AppendStructuredBuffer.Append"
_CONSUME = "ConsumeStructuredBuffer.Consume"
_INCREMENT = "RWStructuredBuffer.IncrementCounter"
_DECREMENT = "RWStructuredBuffer.DecrementCounter"
_EXCHANGE = "RWByteAddressBuffer.InterlockedExchange"
_COMPARE = "RWByteAddressBuffer.InterlockedCompareExchange"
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
class ExchangeProbe:
    compare: bool
    receiver: int
    threads = out_count = 2
    writable_inputs = (1,)
    description = "two original values and the byte address buffer including its guards"

    def slots(self, translated: bool) -> tuple[int, ...]:
        return (0, self.receiver if translated else 8, 1)

    def inputs(self):
        import numpy as np

        # Each invocation reads successive operands starting at its own index.
        # At byte offset 4 compare against 8 (match), at 8 against 0x12345678
        # (miss). Both exchanges must still return the old word.
        return (
            np.array([4, 8, 0x12345678, 0xABCDEF01], np.uint32),
            np.array([43, 8 if self.compare else 13, 17, 47], np.uint32),
        )

    def check_native(self, words):
        import numpy as np

        expected = (
            [8, 17, 43, 0x12345678, 17, 47]
            if self.compare
            else [13, 17, 43, 8, 0x12345678, 47]
        )
        if not np.array_equal(words, expected):
            return False, {"reason": "unexpected native exchange result or buffer"}
        return True, {}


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


BufferProbe = CounterProbe | ExchangeProbe | DimensionsProbe


def buffer_probe(result: Result) -> BufferProbe | None:
    """Use only HLSL probes with known methods and layouts on both ends."""
    feature = result.feature
    if feature.language != "hlsl" or feature.category != "method" or result.reference:
        return None
    name = feature.name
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
        if name in (_EXCHANGE, _COMPARE):
            return ExchangeProbe(name == _COMPARE, receiver)
    return None
