"""Functions that write the outputs of a mesh stage, written out in the stage's entry point.

GLSL and SPIR-V give a mesh stage its vertices, primitives, indices and payload as global variables, so a helper may
write ``gl_MeshVerticesEXT[i].gl_Position`` or set the output counts. HLSL, Metal and Slang pass them to the entry
point as parameters that no other function can take, so the calls of such helpers are replaced by their bodies.
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name
from .stage_varyings import FreshNames
from .warp_helpers import HelperInliner, drop_uncalled_functions

__all__ = ["MESH_OUTPUT_ARRAYS", "inline_mesh_output_helpers"]

MESH_OUTPUT_ARRAYS = frozenset(
    {
        "gl_MeshVerticesEXT",
        "gl_MeshPrimitivesEXT",
        "gl_PrimitivePointIndicesEXT",
        "gl_PrimitiveLineIndicesEXT",
        "gl_PrimitiveTriangleIndicesEXT",
    }
)
_CALLS = frozenset(
    {"SetMeshOutputCounts", "SetMeshOutputsEXT", "DispatchMesh", "EmitMeshTasksEXT"}
)


def inline_mesh_output_helpers(
    program, stage, outputs, refuse, entry_calls=True
) -> bool:
    """Write out the calls in ``stage``'s entry of the functions that use one of the variables ``outputs``.

    ``entry_calls`` says that only the entry point may set the output counts or dispatch the mesh stage.
    ``refuse(detail)`` raises for a function that cannot be written out. Returns whether any call changed.
    """
    entry = stage.entry_point
    outputs = outputs | MESH_OUTPUT_ARRAYS

    def is_output(node):
        if isinstance(node, A.IdentifierNode):
            return node.name in outputs
        if isinstance(node, A.MeshOpNode):
            return entry_calls
        return (
            entry_calls
            and isinstance(node, A.FunctionCallNode)
            and call_name(node) in _CALLS
        )

    def refuse_call(_what, reason, _node):
        refuse(
            "a helper that writes mesh outputs has no form as part of the entry point "
            f"({reason.replace('-', ' ')})"
        )

    lists = [
        functions
        for functions in (
            getattr(program, "functions", None),
            getattr(stage, "local_functions", None),
        )
        if functions
    ]
    inliner = HelperInliner(program, is_output, refuse_call, FreshNames(program).names)
    helpers = inliner.helpers(
        [
            function
            for functions in lists
            for function in functions
            if function is not entry and not _is_entry(program, function)
        ]
    )
    writers, names = inliner.warp_functions(helpers)
    called = {
        call_name(node) for node in entry.walk() if isinstance(node, A.FunctionCallNode)
    }
    if not called & names:
        return False
    inliner.entry(entry, helpers, writers, names)
    drop_uncalled_functions(program, lists, helpers, writers)
    return True


def _is_entry(program, function):
    stages = getattr(program, "stages", None) or {}
    stages = stages.values() if isinstance(stages, dict) else stages
    return any(stage.entry_point is function for stage in stages)
