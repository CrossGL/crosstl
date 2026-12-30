"""Functions that return arrays, in HLSL output.

HLSL's functions return no arrays. The generator returns a vector or a structure in place of a short one, but has
nothing for an array of arrays, nor for a call that is an element of one. Here such a function returns a structure
with the array as its only member, and its calls read that member:

.. code-block:: c

    float[3][2] rows();                 struct rows_result { float values[3][2]; };
    H h = H(rows());                    rows_result rows();
                                        H h = H(rows().values);
"""

from __future__ import annotations

from .. import ast as A
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import child_slot_list, clone, get_child, set_child

__all__ = ["wrap_array_results"]

_MEMBER = "values"


def wrap_array_results(program, target) -> None:
    if str(target or "").lower() not in {"directx", "hlsl"} or not isinstance(
        program, A.ShaderNode
    ):
        return
    functions = [function for function in iter_functions(program) if function.body]
    names = {struct.name for struct in iter_structs(program)}
    declared: dict = {}
    for function in functions:
        declared.setdefault(function.name, []).append(function.return_type)
    # An overloaded name does not say which function a call reaches.
    arrays = {
        name: types[0]
        for name, types in declared.items()
        if len(types) == 1 and isinstance(types[0], A.ArrayType)
    }
    if not arrays:
        return
    wrapped = {
        name
        for name, returned in arrays.items()
        if isinstance(returned.element_type, A.ArrayType)
    }
    for function in functions:
        wrapped |= _array_elements(function.body) & set(arrays)
    results = {}
    for name in sorted(wrapped):
        result = f"{name}_result"
        while result in names:
            result += "_"
        names.add(result)
        results[name] = result
        member = A.StructMemberNode(_MEMBER, clone(arrays[name]))
        program.structs.append(A.StructNode(result, [member]))
    if not results:
        return
    for function in functions:
        _read_members(function.body, results)
        if function.name in results:
            _return_structure(function.body, results[function.name])
            function.return_type = A.NamedType(results[function.name])


def _array_elements(node):
    """The names of the functions whose calls are elements of the array lists below ``node``."""
    found = set()
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if isinstance(node, A.ArrayLiteralNode) and isinstance(
            child, A.FunctionCallNode
        ):
            found.add(call_name(child))
        found |= _array_elements(child)
    return found


def _read_members(node, results):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        _read_members(child, results)
        if isinstance(child, A.FunctionCallNode) and call_name(child) in results:
            set_child(node, field, key, A.MemberAccessNode(child, _MEMBER))


def _return_structure(node, result):
    for field, key in child_slot_list(node):
        child = get_child(node, field, key)
        if not isinstance(child, A.ReturnNode) or child.value is None:
            _return_structure(child, result)
            continue
        value = child.value
        name = f"{result}_value"
        member = A.MemberAccessNode(A.IdentifierNode(name), _MEMBER)
        child.value = A.IdentifierNode(name)
        block = A.BlockNode(
            [
                A.VariableNode(name, A.NamedType(result)),
                A.ExpressionStatementNode(A.AssignmentNode(member, value)),
                child,
            ]
        )
        set_child(node, field, key, block)
