"""WGSL buffers of an entry point whose elements are assigned inside an expression, declared on the module.

``o[s[0].count++] = x`` on a buffer of structures that hold packed vectors becomes a function that stores the words of
``count`` and returns its old value (:mod:`.structured_layouts`). A function of another target is given the buffer. A
WGSL function can't take an entry point's buffer, but names one that the module declares, so the buffers of an entry
point that has such an assignment are declared there, as they would be later on
(:mod:`.compute_entry_resources`). An entry point without one keeps its parameters.
"""

from __future__ import annotations

from .. import ast as A
from .compute_entry_values import _global_names, _is_compute_entry
from .hub_types import iter_functions
from .memory_places import root_name, storage_buffer
from .rewrite import child_slot_list, get_child, is_pure
from .stored_values import is_used

__all__ = ["declare_written_entry_buffers"]


def _written_values(node):
    """The assignments and steps under ``node`` whose value an expression or a condition uses."""
    for slot, key in child_slot_list(node):
        child = get_child(node, slot, key)
        if not isinstance(child, A.ASTNode):
            continue
        used = is_used(node, slot)
        if used and isinstance(child, A.AssignmentNode):
            yield child.target
        elif isinstance(child, A.UnaryOpNode) and child.operator in ("++", "--"):
            # A step whose index has effects reads its place once, which takes a function in a statement too.
            if used or not is_pure(child.operand):
                yield child.operand
        yield from _written_values(child)


def declare_written_entry_buffers(program, planned) -> int:
    """Declare the buffers of the entry points that need it on the module; returns how many.

    ``planned(parameter)`` says whether the elements of a buffer parameter are stored as words.
    """
    from .memory_pointers import declare_entry_resources, declare_on_module

    entries = {
        id(stage.entry_point)
        for stage in (getattr(program, "stages", None) or {}).values()
        if getattr(stage, "entry_point", None) is not None
    }
    count = 0
    for function in iter_functions(program):
        if getattr(function, "body", None) is None or not (
            id(function) in entries or _is_compute_entry(function)
        ):
            continue
        buffers = [
            parameter
            for parameter in getattr(function, "parameters", None) or []
            if storage_buffer(parameter, "param_type", True) is not None
        ]
        words = {parameter.name for parameter in buffers if planned(parameter)}
        if not words or not any(
            root_name(target) in words for target in _written_values(function.body)
        ):
            continue
        declarations = declare_entry_resources(program, function, buffers)
        declare_on_module(program, function, declarations, _global_names(program))
        count += len(declarations)
    return count
