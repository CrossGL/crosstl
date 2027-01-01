"""The size of the distances that a GLSL stage uses in ``gl_in`` and ``gl_out``.

``gl_in[i].gl_ClipDistance[k]`` with a ``k`` that is no constant, and ``gl_in[i].gl_ClipDistance`` as a whole array, need
``gl_in`` declared again with the size of the array (GLSL 4.60 section 7.1.7):
``in gl_PerVertex { vec4 gl_Position; float gl_ClipDistance[2]; } gl_in[];``. The same holds for ``gl_out``, and for the
array that a stage declares for itself, as programs from SPIR-V do: ``out float gl_ClipDistance[2];``.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.stage_distances import distance_sizes
from ..semantics.stage_varyings import literal_int
from ..stage_utils import normalize_stage_name
from .stage_distance_layout import DISTANCE_BUILTINS

__all__ = ["sized_per_vertex_inputs"]

_BLOCKS = {"gl_in": "in", "gl_out": "out"}


def _constant_arrays(stage):
    """The arrays that ``stage`` reads or writes at a constant index, by identity."""
    return {
        id(node.array_expr)
        for node in stage.walk()
        if isinstance(node, A.ArrayAccessNode)
        and literal_int(node.index_expr) is not None
    }


def _sized_blocks(stage, constant):
    """The blocks of vertices with a distance array that is used whole or with an index that is no constant."""
    return {
        node.object_expr.array_expr.name
        for node in stage.walk()
        if isinstance(node, A.MemberAccessNode)
        and node.member in DISTANCE_BUILTINS
        and id(node) not in constant
        and getattr(getattr(node.object_expr, "array_expr", None), "name", None)
        in _BLOCKS
    }


def _own_arrays(stage, constant):
    """``{name: size}`` of the distance arrays that ``stage`` declares and uses whole or with a changing index."""
    used = {
        node.name
        for node in stage.walk()
        if isinstance(node, A.IdentifierNode)
        and node.name in DISTANCE_BUILTINS
        and id(node) not in constant
    }
    sizes = {
        node.name: literal_int(getattr(node.var_type, "size", None))
        for node in getattr(stage, "local_variables", None) or []
        if node.name in used
    }
    return {name: size for name, size in sizes.items() if size}


def _stage_declarations(program, stage, name):
    constant = _constant_arrays(stage)
    members = "".join(
        f"    float {builtin}[{size}];\n"
        for builtin, size in sorted(distance_sizes(program).items())
    )
    code = "".join(
        f"{_BLOCKS[block]} gl_PerVertex {{\n    vec4 gl_Position;\n    float gl_PointSize;\n"
        f"{members}}} {block}[];\n"
        for block in sorted(_sized_blocks(stage, constant))
    )
    direction = "in" if name == "fragment" else "out"
    for builtin, size in sorted(_own_arrays(stage, constant).items()):
        code += f"{direction} float {builtin}[{size}];\n"
    return code


def sized_per_vertex_inputs(codegen, program) -> str:
    """The declarations of distances that the stages of ``program`` need, or an empty string."""
    only = normalize_stage_name(codegen.current_target_stage)
    # A StageMap can have several entries of one kind. Count the actual
    # stages, and leave compute kernels out of these full-tree searches.
    stages = [
        (normalize_stage_name(kind), stage)
        for kind, stage in (getattr(program, "stages", None) or {}).items()
    ]
    if only == "compute" or not any(name != "compute" for name, _ in stages):
        return ""
    if len(stages) == 1:
        # A program of one stage may keep its functions outside the stage.
        name, stage = stages[0]
        constant = _constant_arrays(program)
        if _sized_blocks(program, constant) - _sized_blocks(stage, constant):
            return _stage_declarations(program, program, name)
    code = ""
    for name, stage in stages:
        if name == "compute" or (only is not None and name != only):
            continue
        declared = _stage_declarations(program, stage, name)
        if declared:
            code += codegen.wrap_stage_guard(declared, name)
    return code
