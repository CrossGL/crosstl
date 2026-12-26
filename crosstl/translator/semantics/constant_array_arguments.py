"""Constant arrays that a program passes to functions by value.

GLSL, HLSL and Rust copy an array argument, so a constant table may be one. In C an array parameter is a pointer:
CUDA and HIP take a constant table only through a ``const`` one, which :func:`constant_array_parameters` finds, and no
pointer to private memory of OpenCL C reaches ``__constant`` memory, so :func:`copy_constant_arrays` passes a local
copy there.
"""

from __future__ import annotations

from .. import ast as A
from .declaration_scopes import FreshNames
from .hub_types import call_name, iter_functions
from .rewrite import child_slot_list, clone, get_child, iter_subtree_nodes, set_child

__all__ = ["constant_array_parameters", "copy_constant_arrays"]

_CONSTANT = {"const", "constexpr", "constant", "uniform", "__constant", "__constant__"}
_WRITTEN = {"out", "inout"}


def _words(node):
    return {str(word).lower() for word in getattr(node, "qualifiers", None) or []}


def _program_constants(program):
    """The names of the arrays of ``program`` that hold constants or uniform values, and those of structures of them."""
    names = {node.name for node in getattr(program, "constants", None) or []}
    names.update(
        node.name
        for node in getattr(program, "global_variables", None) or []
        if _words(node) & _CONSTANT
    )
    for block in getattr(program, "cbuffers", None) or []:
        names.add(block.name)
        names.update(member.name for member in getattr(block, "members", None) or [])
    return names


def _root(node):
    while True:
        if isinstance(node, A.IdentifierNode):
            return node.name
        if isinstance(node, A.MemberAccessNode):
            node = node.object_expr
        elif isinstance(node, A.ArrayAccessNode):
            node = node.array_expr
        else:
            return None


def _takes_array(parameter):
    return isinstance(parameter.param_type, A.ArrayType) and not (
        _words(parameter) & _WRITTEN
    )


def constant_array_parameters(program) -> frozenset:
    """``(function, parameter)`` for each by-value array parameter that some call gives a constant array."""
    if not isinstance(program, A.ShaderNode):
        return frozenset()
    constants = _program_constants(program)
    functions = list(iter_functions(program))
    arrays = {}
    for function in functions:
        for index, parameter in enumerate(function.parameters or []):
            if _takes_array(parameter):
                arrays.setdefault((function.name, index), parameter.name)
    if not arrays:
        return frozenset()
    names = {name for name, _index in arrays}
    calls = []
    for function in functions:
        nodes = list(iter_subtree_nodes(function.body)) if function.body else []
        local = {node.name: node for node in nodes if isinstance(node, A.VariableNode)}
        own = {parameter.name for parameter in function.parameters or []}
        for node in nodes:
            if isinstance(node, A.FunctionCallNode) and call_name(node) in names:
                for index, argument in enumerate(node.arguments or []):
                    root = _root(argument)
                    if root is None or (call_name(node), index) not in arrays:
                        continue
                    is_constant = (
                        bool(_words(local[root]) & _CONSTANT)
                        if root in local
                        else root not in own and root in constants
                    )
                    taken = (call_name(node), arrays[call_name(node), index])
                    calls.append((is_constant, (function.name, root), taken))
    found = set()
    while True:
        more = {
            taken
            for is_constant, passed, taken in calls
            if (is_constant or passed in found) and taken not in found
        }
        if not more:
            return frozenset(found)
        found |= more


def copy_constant_arrays(program, target) -> int:
    """Pass local copies of the constant arrays of ``program`` to functions of OpenCL C; returns how many it declares."""
    if target != "opencl" or not isinstance(program, A.ShaderNode):
        return 0
    functions = list(iter_functions(program))
    parameters = {
        function.name: function.parameters or []
        for function in functions
        if any(map(_takes_array, function.parameters or []))
    }
    constants = _program_constants(program) if parameters else ()
    fresh, count = None, 0
    for function in functions if constants else ():
        if function.body is None:
            continue
        nodes = list(iter_subtree_nodes(function.body))
        local = {node.name for node in nodes if isinstance(node, A.VariableNode)}
        local.update(parameter.name for parameter in function.parameters or [])
        copies = {}
        for node in nodes:
            taken = parameters.get(call_name(node), ())
            for field, key in (
                child_slot_list(node)
                if taken and isinstance(node, A.FunctionCallNode)
                else ()
            ):
                if (
                    field != "arguments"
                    or key >= len(taken)
                    or not _takes_array(taken[key])
                ):
                    continue
                argument = get_child(node, field, key)
                used = {
                    item.name
                    for item in iter_subtree_nodes(argument)
                    if isinstance(item, A.IdentifierNode)
                }
                if _root(argument) not in constants or not used <= constants - local:
                    continue
                place = _place(argument)
                if place not in copies:
                    fresh = fresh or FreshNames(program)
                    copies[place] = A.VariableNode(
                        fresh.fresh(f"{_root(argument)}_values"),
                        clone(taken[key].param_type),
                        argument,
                    )
                set_child(node, field, key, A.IdentifierNode(copies[place].name))
        function.body.statements[:0] = copies.values()
        count += len(copies)
    return count


def _place(node):
    """A text that is the same for two places written alike."""
    if isinstance(node, A.IdentifierNode):
        return node.name
    if isinstance(node, A.MemberAccessNode):
        return f"{_place(node.object_expr)}.{node.member}"
    if isinstance(node, A.ArrayAccessNode):
        return f"{_place(node.array_expr)}[{_place(node.index_expr)}]"
    return str(getattr(node, "value", None) or id(node))
