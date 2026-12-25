"""The size of the distances that a GLSL stage reads from ``gl_in``.

``gl_in[i].gl_ClipDistance[k]`` with a ``k`` that is no constant needs ``gl_in`` declared again with the size of the array
(GLSL 4.60 section 7.1.7): ``in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; } gl_in[];``.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.stage_distances import distance_sizes
from ..semantics.stage_varyings import literal_int
from .stage_distance_layout import DISTANCE_BUILTINS

__all__ = ["sized_per_vertex_inputs"]


def _varying_reads(program):
    for node in program.walk():
        if isinstance(node, A.ArrayAccessNode) and literal_int(node.index_expr) is None:
            array = node.array_expr
            block = getattr(getattr(array, "object_expr", None), "array_expr", None)
            if (
                getattr(block, "name", None) == "gl_in"
                and array.member in DISTANCE_BUILTINS
            ):
                return True
    return False


def sized_per_vertex_inputs(program) -> str:
    """The declaration of ``gl_in`` that a program of one stage needs, or an empty string."""
    if len(getattr(program, "stages", None) or {}) != 1 or not _varying_reads(program):
        return ""
    members = "".join(
        f"    float {name}[{size}];\n"
        for name, size in sorted(distance_sizes(program).items())
    )
    return (
        "in gl_PerVertex {\n    vec4 gl_Position;\n    float gl_PointSize;\n"
        f"{members}}} gl_in[];\n"
    )
