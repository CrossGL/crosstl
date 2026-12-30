"""The parameters and variables of an entry point that the functions of its stage may name.

A function of a CrossGL stage reads ``gl_GlobalInvocationID`` or another parameter of the stage's entry point by its
name. HLSL, Slang and Metal output hand such a value to the function as an argument. A name that the program declares
outside its functions is not the entry point's: the function reads that declaration.
"""

from __future__ import annotations

__all__ = ["visible_in_helpers"]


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
