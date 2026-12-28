"""Opt-in generation of independent GLSL entries from one lowered program."""

from __future__ import annotations

import sys

_target = None


def check_workers(count: int) -> None:
    if type(count) is not int or count < 1:
        raise ValueError("max_workers must be a positive integer")


def _initialize(target, recursion_limit):
    """Send the lowered tree once per worker, never once per entry."""
    global _target
    _target = target
    sys.setrecursionlimit(recursion_limit)


def _render(name):
    from ._crosstl import _generate_for_target

    try:
        return _generate_for_target(_target, name)[0]
    except ValueError:
        # Typed refusals have target-specific constructors and some ask for
        # a word-backed retry. Reproduce them in the original process in
        # source order, using the normal retry and diagnostic handling.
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
