"""Pointers that the host puts in a structure and that no function reads, for targets without a type for them.

A CUDA program passes one structure of parameters to all of its kernels::

    struct Params { uchar4* image; int width; };
    __constant__ Params params;

A translation of a kernel that reads only ``params.width`` needs the member ``image`` for the place of the next one. It
becomes a ``uvec2``, which takes a pointer's 8 bytes at a multiple of 8. HLSL and rust-gpu align one to 4 bytes, so
their output has a 64-bit integer.
"""

from __future__ import annotations

from .. import ast as A
from ..codegen.generic_pointer_spaces import is_generic_pointer_type
from .hub_types import call_name, iter_functions, iter_structs
from .rewrite import child_slots, get_child
from .warp import _entries

__all__ = ["keep_places_of_unread_pointers"]

# Their structures hold the pointer itself.
_KEEPS = frozenset({"cuda", "hip", "mojo"})
_LONG_TARGETS = frozenset({"directx", "hlsl", "rust"})
_COPIED = (A.IdentifierNode, A.MemberAccessNode, A.ArrayAccessNode, A.UnaryOpNode)


def _nodes(node):
    pending = [node]
    while pending:
        node = pending.pop()
        yield node
        pending += [get_child(node, *slot) for slot in child_slots(node)]


def _named_structures(type_node, structs):
    """The structures that a value of ``type_node``, or the memory it designates, holds."""
    found, pending = {}, [type_node]
    while pending:
        node = pending.pop()
        for inner in ("element_type", "pointee_type", "referenced_type"):
            if isinstance(getattr(node, inner, None), A.TypeNode):
                pending.append(getattr(node, inner))
        if is_generic_pointer_type(node):
            continue
        pending += getattr(node, "generic_args", None) or []
        struct = structs.get(getattr(node, "name", None))
        if struct is not None and struct.name not in found:
            found[struct.name] = struct
            # The members of an enumeration have no type.
            pending += filter(
                None,
                (
                    getattr(m, "member_type", None)
                    for m in getattr(struct, "members", None) or []
                ),
            )
    return found


def keep_places_of_unread_pointers(program, target) -> set[tuple[str, str]]:
    """Replace unread host pointers with equal-sized integers and return the replaced members."""
    replaced = set()
    if target in _KEEPS or not isinstance(program, A.ShaderNode):
        return replaced
    structs = {
        s.name: s
        for s in iter_structs(program)
        if any(
            is_generic_pointer_type(getattr(m, "member_type", None))
            for m in getattr(s, "members", None) or []
        )
    }
    if not structs:
        return replaced
    everything = {s.name: s for s in iter_structs(program)}
    declared = [
        member.member_type
        for block in program.cbuffers or []
        for member in block.members or []
    ] + [
        variable.var_type
        for variable in program.global_variables or []
        if isinstance(variable, A.VariableNode)
        and (
            {"uniform", "buffer"} & set(variable.qualifiers or [])
            or getattr(variable.var_type, "generic_args", None)
        )
    ]
    for entry in _entries(program):
        declared += [parameter.param_type for parameter in entry.parameters or []]
    filled = {}
    for type_node in declared:
        filled.update(_named_structures(type_node, everything))
    filled = {name: structs[name] for name in filled if name in structs}
    if not filled:
        return replaced
    read = set()
    for function in iter_functions(program):
        for node in _nodes(function):
            if isinstance(node, (A.MemberAccessNode, A.PointerAccessNode)):
                read.add(node.member)
            elif isinstance(node, A.ConstructorNode):
                filled.pop(getattr(node.constructor_type, "name", None), None)
            elif isinstance(node, A.FunctionCallNode):
                filled.pop(call_name(node), None)
            elif isinstance(node, A.VariableNode) and not isinstance(
                node.initial_value, (type(None), *_COPIED, A.FunctionCallNode)
            ):
                for name in _named_structures(node.var_type, everything):
                    filled.pop(name, None)
    for struct in filled.values():
        for member in getattr(struct, "members", None) or []:
            if is_generic_pointer_type(member.member_type) and member.name not in read:
                replaced.add((struct.name, member.name))
                member.member_type = (
                    A.PrimitiveType("u64")
                    if target in _LONG_TARGETS
                    else A.VectorType(A.PrimitiveType("uint"), 2)
                )
    return replaced
