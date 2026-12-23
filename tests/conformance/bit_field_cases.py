"""Inputs and oracle of the bit-field case ``h_bit_fields``.

The oracle packs and unpacks the words with the layout DXC, slangc and the Itanium C++ ABI share for bit-fields of one
type: a unit fills from its lowest bit, and a field that does not fit starts the next one.
"""

from __future__ import annotations

import numpy as np

THREADS = 64
_FIELDS = {"low": (0, 0, 5), "mid": (0, 5, 11), "flag": (0, 16, 1)}
_FIELDS |= {"high": (1, 0, 20), "tail": (1, 20, 12)}


def bit_field_inputs():
    """Words with every bit clear, set and alternating first, then random ones, the unused bits included."""
    words = np.random.default_rng(5467).integers(0, 2**32, THREADS * 2, dtype=np.uint64)
    edges = [0, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0x55555555, 0xAAAAAAAA, 0x1F, 0xFFFFF]
    words[: len(edges)] = edges
    return words.astype(np.uint32)


def _get(words, name):
    word, offset, width = _FIELDS[name]
    return (words[word] >> offset) & ((1 << width) - 1)


def _set(words, name, value):
    word, offset, width = _FIELDS[name]
    mask = (1 << width) - 1
    words[word] = (words[word] & ~(mask << offset)) | ((value & mask) << offset)


def _signed(value, width):
    value &= (1 << width) - 1
    return value - (1 << width) if value >> (width - 1) else value


def _thread(source):
    words = list(source)
    joined = (_get(source, "high") * 4096 + _get(source, "tail")) & 0xFFFFFFFF
    _set(words, "low", _get(words, "low") + 29)
    _set(words, "tail", _get(words, "tail") - 1)
    _set(words, "high", _get(words, "high") ^ 0xFFFFF)
    _set(words, "flag", int(_get(source, "low") > 15))
    values = [
        _get(source, "low"),
        _get(source, "mid"),
        _get(source, "flag") + 2 * _get(words, "flag"),
        _signed(_signed(joined, 9) - 100, 9),
        _signed(joined >> 9, 23),
        _get(words, "low") + 32 * _get(words, "tail"),
    ]
    _set(words, "mid", _get(words, "mid") * 3)
    return [value & 0xFFFFFFFF for value in (*words, *values)]


def o_bit_fields(inputs):
    elements = inputs.reshape(THREADS, 2).tolist()
    return np.array([_thread(words) for words in elements], np.uint32).reshape(-1)
