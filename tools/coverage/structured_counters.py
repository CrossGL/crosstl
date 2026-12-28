"""The storage and observable effects of single-invocation HLSL counter probes.

An append writes zero to the ordinary result buffer even when it succeeds. Compare the
queue and counter too. One invocation makes the append index deterministic.
"""

from __future__ import annotations

from dataclasses import dataclass

from .model import Result

_APPEND = "AppendStructuredBuffer.Append"
_INCREMENT = "RWStructuredBuffer.IncrementCounter"
# DXC and the WGSL emitter put the counter in the first free binding, Slang and
# the GLSL emitter immediately after the queue. Both source registers are fixed.
_COUNTER = {"glsl": 9, "slang": 9, "wgsl": 2}


@dataclass(frozen=True)
class CounterProbe:
    append: bool
    counter: int

    @classmethod
    def for_result(cls, result: Result) -> CounterProbe | None:
        """Only the two scalar HLSL matrix probes with known layouts on both ends."""
        feature = result.feature
        if (
            feature.language == "hlsl"
            and feature.category == "method"
            and feature.name in (_APPEND, _INCREMENT)
            and result.into in _COUNTER
            and not result.reference
        ):
            return cls(feature.name == _APPEND, _COUNTER[result.into])
        return None

    def slots(self, translated: bool) -> tuple[int, ...]:
        """Ordinary input, queue, counter and output in host order."""
        return (0, 8, self.counter if translated else 2, 1)

    def inputs(self):
        import numpy as np

        # Start at index one. Guard both sides of the append and the next counter word.
        return (
            np.array([6.5, 1.5], np.float32),
            np.array([4.25, -0.5, 3.0], np.float32),
            np.array([1, 43], np.uint32),
        )

    def check_native(self, words):
        """A faulty reference cannot establish a result for the translation."""
        import numpy as np

        queue = np.array([4.25, 6.5 if self.append else -0.5, 3.0], np.float32)
        expected = np.array(
            [0 if self.append else 1, *queue.view(np.uint32), 2, 43], np.uint32
        )
        if not np.array_equal(words, expected):
            return False, {"reason": "unexpected native queue, counter or output"}
        return True, {}
