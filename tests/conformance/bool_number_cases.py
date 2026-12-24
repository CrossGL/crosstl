"""Inputs and oracle of the case ``h_bool_numbers``, HLSL's implicit conversions between ``bool`` and numbers."""

from __future__ import annotations

import numpy as np

THREADS = 64


def bool_number_inputs():
    """Zero, one, single bits and the bounds of the comparisons first, then random words of every magnitude."""
    generator = np.random.default_rng(5497)
    words = generator.integers(0, 2**32, THREADS, dtype=np.uint64)
    words >>= generator.integers(0, 32, THREADS, dtype=np.uint64)
    edges = [0, 1, 2, 3, 7, 8, 24, 32, 100, 101, 1000, 1001, 0x80000000, 0x80000001]
    words[: len(edges)] = edges
    return words.astype(np.uint32)


def _thread(x):
    high, odd = x >> 31, x & 1
    steps, rest = 0, x & 0xFFFF
    while rest:
        steps += 2 if rest & 1 else 1
        rest >>= 1
    while steps >> 4:
        steps -= 3 + high
    scaled = 0.5 * odd + high
    any_set = bool(x & 24)
    if not x & 32 or scaled:
        any_set = not any_set
    values = [
        steps,
        x if x & 6 and x != 1 else int(x == 0),
        (x > 100) + (x > 1000) * 2 - high,
        (50 if x > 1000 else 40) << odd,
        (x > 7) + max(high, x & 3),
        -high ^ odd,
        int(np.float32(scaled).view(np.uint32)),
        int(any_set),
    ]
    return [value & 0xFFFFFFFF for value in values]


def o_bool_numbers(inputs):
    return np.array([_thread(x) for x in inputs.tolist()], np.uint32).reshape(-1)
