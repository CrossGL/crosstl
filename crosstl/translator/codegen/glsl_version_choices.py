"""The choices between two forms of GLSL output that depend on the output's version.

Output starts from a low ``#version`` line, which rises to the lowest one that has every construct of the rendered
program (:mod:`.glsl_version_floor`). The raised version may offer another form of something already written, and then
the program is rendered again. Most programs rise past no such choice, so the emitter compares the version through
:func:`compared_version`, which records the comparison, and :func:`raise_changes_forms` tells whether one of them
comes out differently at the raised version.
"""

from __future__ import annotations

import operator

__all__ = ["begin_version_choices", "compared_version", "raise_changes_forms"]


class _ComparedVersion(int):
    """A version number that records what it is compared with."""

    def __new__(cls, number, comparisons):
        version = super().__new__(cls, number)
        version.comparisons = comparisons
        return version

    def _compare(self, comparison, other):
        self.comparisons.add((comparison, int(other)))
        return comparison(int(self), other)

    def __lt__(self, other):
        return self._compare(operator.lt, other)

    def __le__(self, other):
        return self._compare(operator.le, other)

    def __gt__(self, other):
        return self._compare(operator.gt, other)

    def __ge__(self, other):
        return self._compare(operator.ge, other)

    def __eq__(self, other):
        return self._compare(operator.eq, other)

    def __ne__(self, other):
        return self._compare(operator.ne, other)

    __hash__ = int.__hash__


def begin_version_choices(codegen, version_line):
    """Start a rendering of ``codegen`` from ``version_line``: nothing raised it, asked for more or was chosen yet."""
    codegen.glsl_first_version_line = version_line
    codegen.glsl_raised_version_line = None
    codegen.glsl_emission_requirements = []
    codegen.glsl_version_comparisons = set()


def compared_version(codegen, number):
    """``number``, the version of the current ``#version`` line, for a choice between two forms of the output."""
    comparisons = getattr(codegen, "glsl_version_comparisons", None)
    if number is None or comparisons is None:
        return number
    return _ComparedVersion(number, comparisons)


def raise_changes_forms(codegen, first, raised):
    """Whether a choice that the last rendering made at version ``first`` comes out differently at ``raised``."""
    return any(
        comparison(first, other) != comparison(raised, other)
        for comparison, other in codegen.glsl_version_comparisons
    )
