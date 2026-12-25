"""The number of elements of a buffer as an argument of the kernel, in OpenCL C and Mojo output.

An OpenCL C kernel cannot ask how long a buffer is. :func:`lower_buffer_lengths` reads the length of the buffer ``b``
from a kernel argument, ``uint b_length``, that the host sets with ``clSetKernelArg``. It follows the arguments that the
program declares itself, whose positions stay as they were.

A helper function that asks for the length of a buffer it takes receives the length beside the buffer
(:func:`pass_buffer_lengths`). Mojo output uses that too, and a length argument for a buffer that is a parameter of
the kernel itself (``globals_too=False``): its generator gives the buffers declared outside a function theirs.
"""

from __future__ import annotations

from .. import ast as A
from ..semantics.hub_types import call_name
from ..semantics.rewrite import call, child_slots, clone, get_child, set_child
from .opencl_refusals import refuse

__all__ = ["BUFFER_DIMENSIONS", "lower_buffer_lengths", "pass_buffer_lengths"]

BUFFER_DIMENSIONS = "buffer_dimensions"


def _functions(program):
    """``(function, whether it is a kernel)`` of every function of ``program``."""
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
    entries = {
        id(getattr(stage, "entry_point", None))
        for stage in (getattr(program, "stages", None) or {}).values()
    }
    for function in functions:
        marks = {getattr(item, "name", item) for item in function.attributes or []}
        yield function, "stage_entry" in marks or id(function) in entries


def pass_buffer_lengths(program) -> None:
    """Give each helper function that measures a buffer it takes the buffer's length as a parameter."""
    functions = list(_functions(program))
    by_name = {}
    for function, _ in functions:
        by_name.setdefault(function.name, []).append(function)
    pending = [function for function, is_entry in functions if not is_entry]
    while pending:
        helper = pending.pop()
        measured = _measured_parameters(helper)
        if not measured:
            continue
        if len(by_name[helper.name]) != 1:
            refuse("buffer: the length of a buffer that an overloaded function takes")
        used = _names(helper) | {parameter.name for parameter in helper.parameters}
        positions = []
        for index, calls in measured.items():
            name = _unused(f"{helper.parameters[index].name}_length", used)
            helper.parameters.append(A.ParameterNode(name, A.PrimitiveType("uint")))
            for parent, field, key in calls:
                set_child(parent, field, key, A.IdentifierNode(name))
            positions.append(index)
        for function, is_entry in functions:
            called = False
            for slot in list(_slots(function.body)):
                node = get_child(*slot)
                if (
                    isinstance(node, A.FunctionCallNode)
                    and call_name(node) == helper.name
                ):
                    called = True
                    node.arguments.extend(
                        call(BUFFER_DIMENSIONS, [clone(node.arguments[index])])
                        for index in positions
                    )
            if called and not is_entry:
                pending.append(function)


def _measured_parameters(function):
    """``{parameter index: slots of the calls}`` of the parameters whose length ``function`` reads."""
    if function.body is None:
        return {}
    positions = {p.name: index for index, p in enumerate(function.parameters or [])}
    measured = {}
    for slot in list(_slots(function.body)):
        node = get_child(*slot)
        if (
            isinstance(node, A.FunctionCallNode)
            and call_name(node) == BUFFER_DIMENSIONS
            and len(node.arguments) == 1
            and isinstance(node.arguments[0], A.IdentifierNode)
            and node.arguments[0].name in positions
        ):
            measured.setdefault(positions[node.arguments[0].name], []).append(slot)
    return measured


def lower_buffer_lengths(program, globals_too=True) -> None:
    """Read each ``buffer_dimensions(b)`` of ``program`` from a kernel argument; see the module docstring."""
    pass_buffer_lengths(program)
    used, made = set(), {}
    functions = list(_functions(program))
    for function, _ in functions:
        used |= _names(function)
    for function, is_entry in functions:
        parameters = {parameter.name for parameter in function.parameters or []}
        if is_entry:
            own = {}
            _replace(function.body, set(), used, own, parameters)
            function.parameters.extend(
                A.ParameterNode(name, A.PrimitiveType("uint"), qualifiers=["uniform"])
                for name in own.values()
            )
        if globals_too:
            _replace(function.body, set() if is_entry else parameters, used, made)
    for name in made.values():
        program.global_variables.append(
            A.VariableNode(name, A.PrimitiveType("uint"), qualifiers=["uniform"])
        )


def _unused(stem, used):
    name, suffix = stem, 1
    while name in used:
        suffix += 1
        name = f"{stem}_{suffix}"
    used.add(name)
    return name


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


def _replace(body, hidden, used, made, only=None):
    if body is None:
        return
    for parent, field, key in _slots(body):
        query = get_child(parent, field, key)
        if (
            not isinstance(query, A.FunctionCallNode)
            or call_name(query) != BUFFER_DIMENSIONS
        ):
            continue
        buffer = query.arguments[0] if query.arguments else None
        if only is not None and getattr(buffer, "name", None) not in only:
            continue
        if not isinstance(buffer, A.IdentifierNode) or buffer.name in hidden:
            refuse("buffer: the length of a buffer that is no argument of the kernel")
        if buffer.name not in made:
            made[buffer.name] = _unused(f"{buffer.name}_length", used)
        length = A.IdentifierNode(made[buffer.name])
        if len(query.arguments) == 1:
            set_child(parent, field, key, length)
        else:
            query.arguments.append(length)
