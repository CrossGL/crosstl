"""Global resources a GLSL ES program declares and no entry point uses.

A shader file often declares every texture and buffer of a renderer and reads a few of them. A uniform that no stage
reads is not active (OpenGL ES 3.0 section 2.12.6), so an application cannot tell whether it was declared. One whose
type the target lacks, such as a cube array texture in WebGL 2, therefore needs no refusal:
:func:`without_unused_resources` leaves it out, with the functions that only unreachable code calls and that read it.
"""

from __future__ import annotations

from copy import copy

from ..ast import StageMap
from ..semantics.declared_types import _referenced_names, dead_function_ids
from ..semantics.hub_types import iter_functions

__all__ = ["GENERATED", "without_unused_resources"]

# The annotation of a function that a pass wrote for the resource it reads, and that nothing else needs.
GENERATED = "resource_helper"


def _unused_helpers(program, dead, dropped):
    """Exclude only unreachable helpers that would refer to a removed resource or helper."""
    users = {}
    removed = set()
    pending = set(dropped)
    for function in iter_functions(program):
        if id(function) not in dead:
            continue
        if GENERATED in function.annotations:
            removed.add(id(function))
            pending.add(function.name)
        else:
            for name in _referenced_names(function, ()):
                users.setdefault(name, []).append(function)
    while pending:
        for function in users.pop(pending.pop(), ()):
            removed.add(id(function))
            pending.add(function.name)
    return removed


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
            used |= _referenced_names(function, ())
    dropped = {variable.name for variable in unsupported if variable.name not in used}
    if not dropped:
        return program
    kept = copy(program)
    kept.global_variables = [
        variable
        for variable in variables
        if getattr(variable, "name", None) not in dropped
    ]
    if not dead:
        return kept
    removed = _unused_helpers(program, dead, dropped)
    kept.functions = [f for f in program.functions if id(f) not in removed]
    # GLSL imports put helpers on the stage. Preserve duplicate stages and
    # avoid mutating the stage shared with other entry points or targets.
    kept.stages = StageMap()
    for key, stage in program.stages.items():
        if any(id(f) in removed for f in stage.local_functions):
            stage = copy(stage)
            stage.local_functions = [
                f for f in stage.local_functions if id(f) not in removed
            ]
        kept.stages.append(key, stage)
    return kept
