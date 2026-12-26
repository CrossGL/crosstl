"""``layout(early_fragment_tests)`` for WebGL 2, whose GLSL ES 3.00 lacks it.

The layout runs the depth and stencil tests before the fragment shader. That is visible in what a fragment that fails
them stores in buffers and images, which a WebGL 2 shader has none of, and in the depth and the coverage: the depth the
shader writes is not used, and one that discards the fragment, or some of its samples, still updates the depth and the
stencil value (GLSL ES 3.20 section 4.4.1.3). :func:`drop_early_tests` leaves the layout out of a program without any of
these, which gives the same image without it. Another program keeps it, and the generator refuses it.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _nodes
from .scoped_walk import program_stages

__all__ = ["drop_early_tests"]

_LAYOUTS = frozenset({"early_fragment_tests", "earlydepthstencil"})
_LATE_WORDS = frozenset({"clip", "demote", "discard", "discard_fragment"})
_LATE_BUILTINS = ("gl_FragDepth", "gl_FragStencil", "gl_SampleMask")


def drop_early_tests(program) -> None:
    """Leave the layout out of ``program`` where the tests give the same result after the shader."""
    if any(map(_is_late, _nodes(program))):
        return
    for stage in program_stages(program):
        entry = getattr(stage, "entry_point", None)
        for function in (entry, *(getattr(stage, "local_functions", None) or [])):
            if getattr(function, "attributes", None):
                function.attributes = _without_layout(function.attributes)
        kept = []
        for qualifier in getattr(stage, "layout_qualifiers", None) or []:
            if isinstance(qualifier, A.LayoutQualifierNode):
                entries = _without_layout(qualifier.entries)
                if qualifier.entries and not entries:
                    continue
                qualifier.entries = entries
            kept.append(qualifier)
        stage.layout_qualifiers = kept


def _without_layout(attributes):
    return [
        attribute
        for attribute in attributes or []
        if str(getattr(attribute, "name", "")).lower() not in _LAYOUTS
    ]


def _is_late(node):
    names = [getattr(node, field, None) for field in ("name", "semantic", "member")]
    return any(
        name in _LATE_WORDS or name.startswith(_LATE_BUILTINS)
        for name in names
        if isinstance(name, str)
    )
