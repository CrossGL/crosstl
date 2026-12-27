"""Declarations of built-in stage values removed from geometry and tessellation stages for Rust output.

SPIR-V declares every built-in value a stage uses, and the SPIR-V importer writes those declarations into the stage::

    geometry {
        float4 gl_Position @output @gl_Position;
        int gl_InvocationID @input @gl_InvocationID;
        ...
    }

with a ``gl_PerVertex`` structure that no function names. GLSL declares none of them, and the rust-gpu writers of these
stages (:mod:`..codegen.rust_gpu_geometry`, :mod:`..codegen.rust_gpu_tessellation`) add the entry-point parameters of
the built-in values that the stage names. A second declaration made each of them look like a value per vertex.
:func:`drop_builtin_declarations` removes the declarations, so that both forms reach the writers alike.
"""

from __future__ import annotations

from .. import ast as A
from .stage_varyings import stage_name, stages

__all__ = ["drop_builtin_declarations"]

_STAGES = frozenset(
    {
        "geometry",
        "tessellation_control",
        "tessellation_evaluation",
    }
)
_PER_VERTEX = "gl_PerVertex"


def _is_builtin_declaration(variable) -> bool:
    name = str(getattr(variable, "name", None) or "")
    attributes = {
        str(getattr(attribute, "name", attribute))
        for attribute in getattr(variable, "attributes", None) or []
    }
    return (
        isinstance(variable, A.VariableNode)
        and name.startswith("gl_")
        and name in attributes
        and getattr(variable, "initial_value", None) is None
    )


def drop_builtin_declarations(program, target) -> int:
    """Remove the declarations of built-in values in the geometry and tessellation stages; returns how many."""
    if not isinstance(program, A.ShaderNode) or str(target or "").lower() != "rust":
        return 0
    dropped = 0
    for stage in stages(program):
        if stage_name(stage) not in _STAGES:
            continue
        declared = list(getattr(stage, "local_variables", None) or [])
        kept = [
            variable for variable in declared if not _is_builtin_declaration(variable)
        ]
        stage.local_variables = kept
        dropped += len(declared) - len(kept)
    if dropped and not any(
        isinstance(node, A.NamedType) and node.name == _PER_VERTEX
        for node in program.walk()
    ):
        program.structs = [
            struct for struct in program.structs if struct.name != _PER_VERTEX
        ]
    return dropped
