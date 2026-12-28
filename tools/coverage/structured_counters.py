"""The storage and observable effects of single-invocation HLSL counter probes.

An append writes zero to the ordinary result buffer even when it succeeds. Compare the
queue and counter too. One invocation makes the returned index deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import DIRECTIONS, PAIR, Result

_APPEND = "AppendStructuredBuffer.Append"
_CONSUME = "ConsumeStructuredBuffer.Consume"
_INCREMENT = "RWStructuredBuffer.IncrementCounter"
_DECREMENT = "RWStructuredBuffer.DecrementCounter"
# DXC, WGSL and direct SPIR-V use the first free binding. Slang and GLSL
# put the counter immediately after the queue.
_COUNTER = {"glsl": 9, "slang": 9, "spirv": 2, "wgsl": 2}


@dataclass(frozen=True)
class CounterProbe:
    operation: str
    queue: int
    counter: int

    @classmethod
    def for_result(cls, result: Result) -> CounterProbe | None:
        """Use only scalar HLSL probes with known layouts on both ends."""
        feature = result.feature
        if (
            feature.language != "hlsl"
            or feature.category != "method"
            or result.reference
        ):
            return None
        if (
            result.direction == PAIR
            and result.into in _COUNTER
            and feature.name in (_APPEND, _INCREMENT)
        ):
            return cls(feature.name, 8, _COUNTER[result.into])
        if (
            result.direction in DIRECTIONS
            and not result.into
            and feature.name in (_APPEND, _CONSUME, _INCREMENT, _DECREMENT)
        ):
            # A native round trip preserves u8. The CrossGL output probe declares
            # its receiver immediately after fin and outp, so DXC uses u3 for the count.
            if result.direction == "output":
                return cls(feature.name, 2, 3)
            return cls(feature.name, 8, 2)
        return None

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
