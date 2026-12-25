"""Global resources a GLSL ES program declares and no entry point uses.

A shader file often declares every texture and buffer of a renderer and reads a few of them. A uniform that no stage
reads is not active (OpenGL ES 3.0 section 2.12.6), so an application cannot tell whether it was declared. One whose
type the target lacks, such as a cube array texture in WebGL 2, therefore needs no refusal:
:func:`without_unused_resources` leaves it out, with the functions that only unreachable code calls and that read it.
"""

from __future__ import annotations

from copy import copy

from ..ast import IdentifierNode
from ..semantics.declared_types import dead_function_ids
from ..semantics.hub_types import iter_functions

__all__ = ["GENERATED", "without_unused_resources"]

# The annotation of a function that a pass wrote for the resource it reads, and that nothing else needs.
GENERATED = "resource_helper"


def _names(node):
    return {found.name for found in node.walk() if isinstance(found, IdentifierNode)}


def without_unused_resources(program, is_unsupported):
    """``program`` without the unused global variables ``is_unsupported`` picks; the same object if it has none."""
    variables = list(getattr(program, "global_variables", None) or [])
    unsupported = [
        variable
        for variable in variables
        if isinstance(getattr(variable, "name", None), str) and is_unsupported(variable)
    ]
    if not unsupported:
        return program
    dead = dead_function_ids(program)
    used = set()
    for function in iter_functions(program):
        if id(function) not in dead:
            used |= _names(function)
    dropped = {variable.name for variable in unsupported if variable.name not in used}
    if not dropped:
        return program
    kept = copy(program)
    kept.global_variables = [
        variable
        for variable in variables
        if getattr(variable, "name", None) not in dropped
    ]
    kept.functions = [
        function
        for function in program.functions
        if id(function) not in dead
        or not (dropped & _names(function) or GENERATED in function.annotations)
    ]
    return kept
