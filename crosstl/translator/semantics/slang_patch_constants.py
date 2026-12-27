"""A primitive id that a patch-constant function takes and never reads, in Slang output.

slangc refuses an ``SV_PrimitiveID`` parameter of such a function for SPIR-V (E57002) and takes it for HLSL.
:func:`drop_unread_patch_primitive_ids` leaves the parameter out where the function does not read it.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.ast_walk import walk_ast_values
from .stage_varyings import attribute_text, builtin, stages

__all__ = ["drop_unread_patch_primitive_ids"]


def _patch_constant_names(program):
    entries = [stage.entry_point for stage in stages(program)]
    return {
        attribute_text(attribute.arguments[0])
        for entry in [*entries, *(program.functions or [])]
        for attribute in getattr(entry, "attributes", None) or []
        if attribute.name.lower() == "patchconstantfunc" and attribute.arguments
    }


def drop_unread_patch_primitive_ids(program, target) -> None:
    """Drop the unread primitive ids of the patch-constant functions of ``program``."""
    if target != "slang":
        return
    names = _patch_constant_names(program)
    if not names:
        return
    functions = list(program.functions or [])
    for stage in stages(program):
        functions += stage.local_functions or []
    for function in functions:
        if function.name not in names:
            continue
        read = {
            node.name
            for node in walk_ast_values(function.body)
            if isinstance(node, A.IdentifierNode)
        }
        function.parameters = [
            parameter
            for parameter in function.parameters or []
            if parameter.name in read or builtin(parameter) != "gl_PrimitiveID"
        ]
