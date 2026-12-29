"""Functions that read memory through a pointer to another type and that no entry point reaches.

PyTorch's ``c10/metal/utils.h``, which nearly all of its kernels include, defines a helper that copies bytes in the
largest units that their addresses allow, ``*reinterpret_cast<device uint4*>(dst + i) = ...``. Few kernels call it.
A target without pointers writes such an access on the words of the buffer that the pointer is into, which only a
call from a kernel tells. The function was dropped for that reason in the end, but it made the translator look for
pointers in every kernel, and write the buffers of all of them as bytes.
"""

from __future__ import annotations

from .. import ast as A
from .declared_types import _dead_functions, _function_lists
from .hub_types import call_name

__all__ = ["drop_unreached_views"]


def drop_unreached_views(program) -> int:
    """Remove the functions with reinterpreted pointers that no entry point reaches, and those that call them."""
    unreached = [
        (function, [*function.body.walk()])
        for functions in _function_lists(program)
        for function in functions
        if isinstance(function, A.FunctionNode)
        and isinstance(function.body, A.BlockNode)
    ]
    views = {
        id(function)
        for function, nodes in unreached
        if any(isinstance(node, A.PointerReinterpretNode) for node in nodes)
    }
    if not views:
        return 0
    dead = _dead_functions(program, function_entries=True)
    dropped = views & dead
    names = {function.name for function, _ in unreached if id(function) in dropped}
    changed = bool(names)
    while changed:
        changed = False
        for function, nodes in unreached:
            if (
                id(function) in dead
                and id(function) not in dropped
                and any(
                    isinstance(node, A.FunctionCallNode) and call_name(node) in names
                    for node in nodes
                )
            ):
                dropped.add(id(function))
                names.add(function.name)
                changed = True
    for functions in _function_lists(program):
        functions[:] = [item for item in functions if id(item) not in dropped]
    return len(dropped)
