"""Array references that receive a member array, for HLSL.

A Metal helper takes an array of a constant structure by reference, as PyTorch's EmbeddingBag does::

    void write(device I* out, const constant array<uint, 2>& strides, uint row);
    write(max_indices, params.max_indices_strides, row);

An HLSL function takes memory only as a whole buffer or as a value. ``strides`` is neither the buffer nor one of its
elements, so the HLSL generator, which reads a ``constant`` array parameter as a pointer into a buffer, refused the call.
The helper cannot write through such a reference, and nothing else writes a constant buffer during a dispatch, so
:func:`pass_member_arrays_by_value` drops the address space of a parameter whose calls all pass arrays of a known size
that are values already. ``device const`` memory can change while the helper runs and keeps its reference.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import function_body_nodes, program_function_nodes
from .hub_types import call_name, iter_structs

__all__ = ["pass_member_arrays_by_value"]

_TARGETS = frozenset({"directx", "hlsl"})
_WRITTEN = frozenset({"out", "inout", "device", "threadgroup", "workgroup"})


def pass_member_arrays_by_value(program, target) -> int:
    """Pass member arrays to ``constant T name[N]`` parameters by value; returns how many parameters changed."""
    if target not in _TARGETS or not isinstance(program, A.ShaderNode):
        return 0
    functions = program_function_nodes(program)
    references = {}
    for function in functions:
        for index, parameter in enumerate(function.parameters or []):
            if _is_array_reference(parameter):
                references.setdefault((function.name, index), []).append(parameter)
    if not references:
        return 0
    arguments = _arguments(functions, references)
    sized = _sized_members(program)
    passed = {key for key in references if arguments.get(key)}
    # A reference that a helper hands on is a value only if its own parameter becomes one.
    while True:
        kept = {
            key
            for key in passed
            if all(
                _is_member_array(node, sized)
                or _reference_key(function, node, references) in passed
                for function, node in arguments[key]
            )
        }
        if kept == passed:
            break
        passed = kept
    changed = 0
    for key in passed:
        for parameter in references[key]:
            parameter.qualifiers = [
                qualifier
                for qualifier in parameter.qualifiers
                if str(qualifier).lower() != "constant"
            ]
            changed += 1
    return changed


def _is_array_reference(parameter):
    value_type = parameter.param_type
    qualifiers = {
        str(qualifier).lower()
        for qualifier in getattr(parameter, "qualifiers", None) or []
    }
    return (
        "constant" in qualifiers
        and not qualifiers & _WRITTEN
        and not {
            attribute.name for attribute in getattr(parameter, "attributes", None) or []
        }
        - {"maybe_unused"}
        and _is_sized_array(value_type)
    )


def _is_sized_array(value_type):
    return (
        isinstance(value_type, A.ArrayType)
        and value_type.size is not None
        and not isinstance(value_type.element_type, (A.ArrayType, A.PointerType))
    )


def _arguments(functions, references):
    """``{(function, index): [(caller, argument)]}`` of the calls that pass an argument to one of ``references``."""
    names = {name for name, _index in references}
    passed = {}
    for function in functions:
        if not isinstance(getattr(function, "body", None), A.BlockNode):
            continue
        for node in function_body_nodes(function):
            if not isinstance(node, A.FunctionCallNode):
                continue
            name = call_name(node)
            if name not in names:
                continue
            for index, argument in enumerate(node.arguments):
                if (name, index) in references:
                    passed.setdefault((name, index), []).append((function, argument))
    return passed


def _sized_members(program):
    """The names that only arrays of a known size have among the members of the program's structures."""
    sized, others = set(), set()
    for struct in iter_structs(program):
        for member in getattr(struct, "members", None) or []:
            member_type = getattr(member, "member_type", None)
            (sized if _is_sized_array(member_type) else others).add(member.name)
    return sized - others


def _is_member_array(node, sized):
    return isinstance(node, A.MemberAccessNode) and node.member in sized


def _reference_key(function, node, references):
    """The key of the array reference of ``function`` that ``node`` names, or ``None``."""
    if not isinstance(node, A.IdentifierNode):
        return None
    for index, parameter in enumerate(function.parameters or []):
        if parameter.name == node.name:
            key = (function.name, index)
            return key if key in references else None
    return None
