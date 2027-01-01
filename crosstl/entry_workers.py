"""Opt-in generation of independent GLSL entries from one lowered program."""

from __future__ import annotations

import gc
import sys
from enum import Enum


class Retry(Enum):
    WORD_VIEWS = "word_views"


_target = None


def check_workers(count: int) -> None:
    if type(count) is not int or count < 1:
        raise ValueError("max_workers must be a positive integer")


def _initialize(target, recursion_limit):
    """Send the lowered tree once per worker, never once per entry."""
    global _target
    _target = target
    sys.setrecursionlimit(recursion_limit)
    if sys.implementation.name == "cpython":
        # This process serves just one program. Its imported tree stays alive
        # for every entry, so keep it out of cyclic collections while still
        # collecting the temporary graphs built by each render.
        gc.freeze()


def _render(name):
    from ._crosstl import _generate_for_target
    from .translator.semantics.word_view_fallback import should_retry_with_words

    try:
        return _generate_for_target(_target, name)[0]
    except ValueError as error:
        # Target-specific exceptions cannot reliably cross the process
        # boundary. Pass back just the next step when it is known.
        if should_retry_with_words(_target.program, error):
            return Retry.WORD_VIEWS
        return None


def parallel_entries(generator, target, names, max_workers):
    """Generate from entry-scoped copies only. Keep custom generators in the calling process."""
    if max_workers == 1 or len(names) < 2 or target.normalized_backend != "opengl":
        return {}

    from .translator.codegen.GLSL_codegen import GLSLCodeGen

    if type(generator) is not GLSLCodeGen:
        return {}

    from concurrent.futures import ProcessPoolExecutor

    with ProcessPoolExecutor(
        max_workers=min(max_workers, len(names)),
        initializer=_initialize,
        initargs=(target, sys.getrecursionlimit()),
    ) as pool:
        return dict(zip(names, pool.map(_render, names)))
