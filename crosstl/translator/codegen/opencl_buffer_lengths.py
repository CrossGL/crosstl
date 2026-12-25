"""The number of elements of a buffer in OpenCL C output.

An OpenCL C kernel cannot ask how long a buffer is. :func:`lower_buffer_lengths` reads the length of the buffer ``b``
from a kernel argument, ``uint b_length``, that the host sets with ``clSetKernelArg``. It follows the arguments that the
program declares itself, whose positions stay as they were.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.rewrite import child_slots, get_child, set_child
from .opencl_refusals import refuse

__all__ = ["BUFFER_DIMENSIONS", "lower_buffer_lengths"]

BUFFER_DIMENSIONS = "buffer_dimensions"


def lower_buffer_lengths(program) -> None:
    """Read each ``buffer_dimensions(b)`` of ``program`` from a kernel argument; see the module docstring."""
    functions = [
        *(getattr(program, "functions", None) or []),
        *(
            function
            for stage in (getattr(program, "stages", None) or {}).values()
            for function in [
                *(getattr(stage, "local_functions", None) or []),
                getattr(stage, "entry_point", None),
            ]
            if function is not None
        ),
    ]
    used, made = set(), {}
    for function in functions:
        used |= _names(function)
    for function in functions:
        hidden = set()
        if "stage_entry" not in {
            getattr(item, "name", item) for item in function.attributes or []
        }:
            hidden = {parameter.name for parameter in function.parameters or []}
        _replace(function.body, hidden, used, made)
    for name in made.values():
        program.global_variables.append(
            A.VariableNode(name, A.PrimitiveType("uint"), qualifiers=["uniform"])
        )


def _slots(node):
    """Every ``(parent, field, key)`` below ``node``."""
    stack = [node]
    while stack:
        parent = stack.pop()
        for field, key in list(child_slots(parent)):
            yield parent, field, key
            child = get_child(parent, field, key)
            if isinstance(child, A.ASTNode):
                stack.append(child)


def _names(node):
    children = (get_child(*slot) for slot in _slots(node))
    return {
        child.name
        for child in children
        if isinstance(getattr(child, "name", None), str)
    }


def _replace(body, hidden, used, made):
    if body is None:
        return
    for parent, field, key in _slots(body):
        call = get_child(parent, field, key)
        if (
            not isinstance(call, A.FunctionCallNode)
            or call_name(call) != BUFFER_DIMENSIONS
        ):
            continue
        buffer = call.arguments[0] if call.arguments else None
        if not isinstance(buffer, A.IdentifierNode) or buffer.name in hidden:
            refuse("buffer: the length of a buffer that is no argument of the kernel")
        if buffer.name not in made:
            name, suffix = f"{buffer.name}_length", 1
            while name in used:
                suffix += 1
                name = f"{buffer.name}_length_{suffix}"
            used.add(name)
            made[buffer.name] = name
        length = A.IdentifierNode(made[buffer.name])
        if len(call.arguments) == 1:
            set_child(parent, field, key, length)
        else:
            call.arguments.append(length)
