"""The parameters and variables of an entry point that the functions of its stage may name.

A function of a CrossGL stage reads ``gl_GlobalInvocationID`` or another parameter of the stage's entry point by its
name. HLSL, Slang and Metal output hand such a value to the function as an argument. A name that the program declares
outside its functions is not the entry point's: the function reads that declaration.
"""

from __future__ import annotations

from ..semantics.declaration_scopes import FreeReads

__all__ = ["read_in_helper", "visible_in_helpers"]


def visible_in_helpers(program, stage, entry_values):
    """The items of ``entry_values``, ``name -> declaration``, that no outer declaration of the same name replaces."""
    outer = {
        getattr(declaration, "name", None)
        for owner, field in (
            (program, "constants"),
            (program, "global_variables"),
            (stage, "local_variables"),
        )
        for declaration in getattr(owner, field, None) or []
    }
    return {name: node for name, node in entry_values.items() if name not in outer}


def read_in_helper(function, stage_parameters):
    """A loop or local declaration hides the stage value only inside its scope."""
    if not stage_parameters:
        return set()
    return set(FreeReads(function, stage_parameters).reads)
