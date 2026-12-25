"""Inputs and oracles of the cases ``h_brace_lists`` and ``m_brace_lists``, initializer lists without inner braces."""

from __future__ import annotations

import numpy as np

THREADS = 64
OUTPUTS = 8 * THREADS


def brace_list_inputs():
    """Two small whole numbers per thread, so that every sum is exact in binary32."""
    generator = np.random.default_rng(5485)
    return generator.integers(-50, 50, 2 * THREADS).astype(np.float32)


def _weighted(*values):
    return sum(value * 2.0**index for index, value in enumerate(values))


def o_hlsl_brace_lists(inputs):
    rows = []
    for x, y in inputs.reshape(-1, 2).tolist():
        rows += [
            _weighted(x, y, x + y),
            _weighted(x, y, x - y),
            _weighted(x, y, 3.0),
            _weighted(x + y, y, x, 4.0) + 9,
            _weighted(y, x, x, y, 5.0),
            _weighted(y, 3.0),
            _weighted(y, 2.0 * y, -y),
            3.0 + 5.0 * x + 4.0 * y + 7 + 7,
        ]
    return np.array(rows, np.float32)


def o_metal_brace_lists(inputs):
    rows = []
    for x, y in inputs.reshape(-1, 2).tolist():
        rows += [
            _weighted(x, y, x + y),
            _weighted(x, y, x + y),
            _weighted(y, x, 1.0),
            _weighted(y, 2.0, y, y) + 7,
            _weighted(x, 0.0, x, 0.0),
            _weighted(x, y, 3.0, 4.0, y),
            _weighted(y, 0.0, 0.0, y, 0.0),
            3.0 * x + 5.0 * y,
        ]
    return np.array(rows, np.float32)
