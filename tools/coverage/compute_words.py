"""Numerical inputs and output comparisons shared by isolated compute workers."""

from __future__ import annotations

from . import scalar_operators

THREADS = 64
# Input elements one thread may read past its own: three 4x4 matrix arguments.
SPAN = 48
# Bound on inexact results: 2^-20 of the larger, and of 64 at least, the largest product of two
# four-component vectors whose components are inputs, which are smaller than 4. That is 16 rounding errors.
_ROUNDING = 2.0**-20
_LARGEST_DOT = 64.0
# The word the harness fills an output buffer with, which a probe that does not write there leaves.
_UNWRITTEN = 0xA5A5A5A5
# The elements of every eight of an atomic probe's integer input that hold a word chosen for what the probe works on, an
# output element that starts as :data:`_UNWRITTEN`: that word itself, so a compare-exchange finds it, and the two that
# an unsigned maximum and a signed minimum keep instead of it, all in some of the invocations.
_ATOMIC_WORDS = {0: _UNWRITTEN, 2: 0xFFFFFFF0, 5: 0x80000000}
DIVERGED = "computes different results from the native probe"
REJECTED = "is rejected by the runtime"
# Harness outcomes of a translation that ran, or failed to, where its native probe ran.
_BROKEN = {
    "memory-corruption": "writes outside its output buffer or into its input buffer",
    "driver-rejected": REJECTED,
    "diverged": DIVERGED,
}


def inputs(buffer: str, atomic: bool = False):
    """The input every probe reading ``buffer`` gets, the same on every run; ``atomic`` for a probe of an atomic
    operation, whose input also holds the words of :data:`_ATOMIC_WORDS`, of which a float one takes the first.
    """
    import numpy as np

    count = THREADS + SPAN
    generator = np.random.default_rng(0)
    if buffer == "fin":
        data = generator.uniform(-4.0, 4.0, count).astype(np.float32)
    else:
        dtype = np.int32 if buffer == "iin" else np.uint32
        data = generator.integers(0, 16, count).astype(dtype)
    if atomic:
        words = data.view(np.uint32)
        for element, word in _ATOMIC_WORDS.items():
            if buffer != "fin" or word == _UNWRITTEN:
                words[element::8] = word
    return data


def direct_inputs(name: str, buffer: str):
    """Inputs for direct readbacks, including comparison ties and conditional writes."""
    import numpy as np

    if name == "short-circuit-logic":
        # Exercise zero divisors, both sides of || and both paths that leave the output untouched.
        if buffer == "fin":
            return np.resize(np.array([2, -1, 2, 2, 1, -1], np.float32), THREADS + SPAN)
        if buffer == "iin":
            return np.resize(np.array([1, 0, -1, 2, 0, 1], np.int32), THREADS + SPAN)
    values = inputs(buffer)
    if buffer == "iin" and name in scalar_operators.INPUTS:
        scalar_operators.seed(name, values, THREADS)
    return values


def short_circuit_writes(kind: str, words) -> bool:
    """Require the exact pattern, including untouched lanes 3 and 4 in each block of six."""
    import numpy as np

    one, two = np.array([1.0, 2.0], np.float32).view(np.uint32)
    expected = np.array([one, two, two, _UNWRITTEN, _UNWRITTEN, two], np.uint32)
    return kind == "float" and np.array_equal(words, np.resize(expected, THREADS))


def difference(
    native,
    translated,
    exact=None,
    within: float | None = None,
    exact_within: float = 0.0,
    *,
    floating: bool = True,
    checked_vector: bool = False,
) -> str:
    """How the output words ``translated`` differ from ``native``, or an empty string when they match.

    In a floating output, two NaNs match whatever their payload. ``exact``, when given, holds the words
    the exact result writes at the start of the output (:func:`exact_words`); a translated word there also matches
    when it is the exact one, or a float at most ``exact_within`` times the exact one from it. ``within``, when given, is
    the relative distance of :func:`rounding` at which two floats match. Zero allows zeros of either sign to match.

    For checked integer vectors the exact result, if available, is required. All words are compared bitwise,
    including integers whose bits would describe NaNs.
    """
    import numpy as np

    if checked_vector:
        expected = native
        if exact is not None:
            expected = native.copy()
            expected[: len(exact)] = exact
        return _disagreement(expected, translated, expected != translated, exact)

    differ = native != translated
    if floating:
        floats = (native.view(np.float32), translated.view(np.float32))
        differ &= ~(np.isnan(floats[0]) & np.isnan(floats[1]))
    if exact is not None:
        count = len(exact)
        written = translated[:count]
        differ[:count] &= written != exact
        if floating:
            differ[:count] &= ~(
                np.isnan(floats[1][:count]) & np.isnan(exact.view(np.float32))
            )
        if floating and exact_within:
            values = exact.view(np.float32).astype(np.float64)
            differ[:count] &= ~np.isclose(
                written.view(np.float32), values, rtol=exact_within, atol=0
            )
    if floating and within is not None:
        wide = [np.where(np.isfinite(f), f, np.nan).astype(np.float64) for f in floats]
        largest = np.fmax(np.fmax(np.abs(wide[0]), np.abs(wide[1])), _LARGEST_DOT)
        near = np.abs(wide[0] - wide[1]) <= within * largest
        differ &= ~near | (native == _UNWRITTEN) | (translated == _UNWRITTEN)
    return _disagreement(native, translated, differ)


def _disagreement(expected, translated, differ, exact=None) -> str:
    import numpy as np

    if not differ.any():
        return ""
    word = int(np.argmax(differ))
    checked = exact is not None and word < len(exact)
    reference = "the exact checked result is" if checked else "the native probe writes"
    detail = f"{DIVERGED}'s exact checked result" if checked else DIVERGED
    return (
        f"{detail}\n{int(differ.sum())} output words differ. The first, word {word}, is "
        f"{int(translated[word]):#010x}; {reference} {int(expected[word]):#010x}."
    )
