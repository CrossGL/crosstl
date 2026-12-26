"""The binding numbers that a program has taken, with fast searches.

A file of kernels can declare tens of thousands of resources. Searching a list of all taken ranges for every one of them
took most of the translation's time.
"""

from __future__ import annotations

from bisect import bisect_right

__all__ = ["BindingRanges"]

# Ranges up to this many numbers are searched number by number.
_FEW = 64


def _overlap(start, end, used_start, used_end):
    return (used_end is None or start <= used_end) and (
        end is None or used_start <= end
    )


class BindingRanges(list):
    """``(start, end, name)`` of each taken range in the order they were taken; ``end`` is ``None`` without a limit."""

    def __init__(self):
        super().__init__()
        self._single = {}  # Number -> the positions of the ranges that are that number.
        self._wide = []  # The positions of the other ranges.
        self._starts, self._ends = [], []  # The taken numbers as disjoint, sorted runs.

    def append(self, item):
        start, end, _name = item
        if start == end:
            self._single.setdefault(start, []).append(len(self))
        else:
            self._wide.append(len(self))
        super().append(item)
        self._take(start, float("inf") if end is None else end)

    def _take(self, start, end):
        first = bisect_right(self._ends, start - 2)
        last = first
        while last < len(self._starts) and self._starts[last] <= end + 1:
            start = min(start, self._starts[last])
            end = max(end, self._ends[last])
            last += 1
        self._starts[first:last] = [start]
        self._ends[first:last] = [end]

    def overlapping(self, start, end):
        """The taken ranges that share a number with ``start`` to ``end``, in the order they were taken."""
        if end is None or end - start >= _FEW:
            return [item for item in self if _overlap(start, end, item[0], item[1])]
        positions = [
            position
            for number in range(start, end + 1)
            for position in self._single.get(number, ())
        ]
        positions.extend(
            position
            for position in self._wide
            if _overlap(start, end, self[position][0], self[position][1])
        )
        return [self[position] for position in sorted(positions)]

    def first_free(self, binding, count):
        """The first number from ``binding`` on with ``count`` free ones, or ``None``; ``None`` counts to infinity."""
        size = float("inf") if count is None else max(count, 1)
        run = bisect_right(self._ends, binding - 1)
        while run < len(self._starts) and self._starts[run] < binding + size:
            if self._ends[run] == float("inf"):
                return None
            binding = self._ends[run] + 1
            run += 1
        return binding
