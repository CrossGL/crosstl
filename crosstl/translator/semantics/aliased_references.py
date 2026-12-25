"""References to overlapping memory, which WGSL takes no two pointers to.

A C++ function with two ``thread T&`` parameters may be called with two elements of one array:

.. code-block:: c

    void swap(thread uint& a, thread uint& b);
    swap(v[j], v[j + 1]);

WGSL refuses the call when both parameters are pointers that may overlap and one is written (WGSL section 11.4,
"Alias Analysis"). :func:`point_aliased_references` declares the parameters of such a function, and of the functions it
passes them on to, as pointers, and :mod:`.memory_pointers` then passes the variable once with an index for each of
them. ``inout`` parameters that copy, as in HLSL and GLSL, keep the generator's refusal.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from ..codegen.wgsl_parameter_lowering import disjoint_lvalues
from .hub_types import call_name
from .memory_places import _root_name
from .structured_layouts import _substitute

__all__ = ["point_aliased_references"]

_TARGETS = frozenset({"wgsl", "webgpu"})


def point_aliased_references(program, target) -> bool:
    """Make pointers of the reference parameters that calls give overlapping memory; whether there were any."""
    if target not in _TARGETS:
        return False
    functions = {}
    for function in program_function_nodes(program):
        if isinstance(getattr(function, "body", None), A.BlockNode):
            functions.setdefault(function.name, []).append(function)
    references = {
        name: found
        for name, overloads in functions.items()
        if len(overloads) == 1 and len(found := _references(overloads[0])) > 1
    }
    if not references:
        return False
    calls = [
        (function.name, node)
        for overloads in functions.values()
        for function in overloads
        for node in function_body_nodes(function)
        if isinstance(node, A.FunctionCallNode) and call_name(node) in references
    ]
    pending = [call_name(node) for _name, node in calls if _overlaps(node, references)]
    pointed = set()
    while pending:
        name = pending.pop()
        if name in pointed:
            continue
        pointed.add(name)
        own = {functions[name][0].parameters[index].name for index in references[name]}
        pending += [
            call_name(node)
            for caller, node in calls
            if caller == name
            and sum(
                _root_name(node.arguments[index]) in own
                for index in references[call_name(node)]
            )
            > 1
        ]
    for _name, node in calls:
        if call_name(node) in pointed:
            for index in references[call_name(node)]:
                node.arguments[index] = A.UnaryOpNode("&", node.arguments[index])
            node.args = node.arguments
    for name in pointed:
        _declare_pointers(functions[name][0], references[name])
    return bool(pointed)


def _references(function):
    """The positions of the parameters of ``function`` that are references to private memory."""
    return [
        index
        for index, parameter in enumerate(function.parameters or [])
        if {"inout", "thread"} <= {str(q) for q in parameter.qualifiers or []}
        and not isinstance(parameter.param_type, (A.ArrayType, A.PointerType))
    ]


def _overlaps(node, references):
    """Whether the call ``node`` gives two references parts of one variable that may be the same."""
    given = [node.arguments[index] for index in references[call_name(node)]]
    return any(
        _root_name(first) is not None
        and _root_name(first) == _root_name(second)
        and not disjoint_lvalues(first, second)
        for position, first in enumerate(given)
        for second in given[position + 1 :]
    )


def _declare_pointers(function, positions):
    names = set()
    for index in positions:
        parameter = function.parameters[index]
        names.add(parameter.name)
        parameter.param_type = A.PointerType(
            parameter.param_type, address_space="thread"
        )
        parameter.vtype = parameter.param_type
        parameter.qualifiers = [
            q for q in parameter.qualifiers if str(q) not in ("inout", "thread")
        ]
    _substitute(
        function.body,
        {name: A.UnaryOpNode("*", A.IdentifierNode(name)) for name in names},
    )
