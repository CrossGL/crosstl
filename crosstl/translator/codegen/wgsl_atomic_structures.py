"""Structures for the atomic buffers of WGSL that share their structure with other memory.

WGSL marks atomic memory by its type, so a structure whose member one buffer updates atomically has a member
``atomic<u32>``. Such a structure cannot be the element of a read-only buffer, the type of a local or a parameter
(WGSL section 6.2.8). In GLSL, HLSL, Metal, CUDA and HIP the same structure serves all of them. A GPU hash table has a
table and a list of new entries with one structure:

.. code-block:: c

    atomicCAS(&table[slot].key, empty, kvs[id].key);

:func:`separate_atomic_structures` gives the memory that atomic built-ins address a copy of the structure,
``KeyValue_atomic``, with the same layout, and everything else keeps ``KeyValue`` without atomics.
"""

from __future__ import annotations

import copy

from ..ast import ASTNode, NamedType, TypeNode
from .wgsl_buffer_atomics import _layers, _set, _walk, with_innermost

__all__ = ["separate_atomic_structures"]


def separate_atomic_structures(program, declared):
    """Copy the structures of the memory atomic built-ins address that other memory shares; whether there are any.

    ``program`` is the ``_Program`` of :mod:`.wgsl_buffer_atomics` with its slots, and ``declared`` holds the names of
    structures that declare a member ``atomic<T>`` themselves.
    """
    ast, roots = program.ast, program.atomic_roots
    held = {
        name
        for name in program.atomic_struct_names()
        if not _nested(program, name) & declared
    }
    if not held:
        return False
    shared = set()
    for name, vtype in program.module_types.items():
        if name not in roots:
            shared.add(_name(vtype))
    for function, resources, _ in program.functions:
        shared.add(_name(function.return_type))
        for parameter in function.parameters or []:
            if id(parameter) not in resources:
                shared.add(_name(parameter.param_type))
        for node in _walk(function.body):
            shared.add(_name(getattr(node, "var_type", None)))
    if not held & shared:
        return False
    taken = set(program.structs)
    names = {}
    for name in sorted(held):
        copied = f"{name}_atomic"
        while copied in taken:
            copied += "_"
        taken.add(copied)
        names[name] = copied

    def renamed(vtype):
        name = _name(vtype)
        return with_innermost(vtype, NamedType(names[name])) if name in names else vtype

    for structs in _struct_lists(ast):
        for struct in list(structs):
            if getattr(struct, "name", None) in names:
                made = copy.deepcopy(struct)
                made.name = names[struct.name]
                for member in made.members or []:
                    member.member_type = renamed(member.member_type)
                structs.insert(structs.index(struct) + 1, made)
    for variables in _variable_lists(ast):
        for variable in variables:
            if variable.name in roots:
                _set(variable, var_type=renamed(variable.var_type))
    for function, resources, _ in program.functions:
        for parameter in function.parameters or []:
            if id(parameter) in resources and parameter.name in roots:
                parameter.param_type = renamed(parameter.param_type)
    return True


def _name(vtype):
    if not isinstance(vtype, TypeNode):
        return None
    inner = _layers(vtype)[1]
    return getattr(inner, "name", None) if isinstance(inner, ASTNode) else None


def _nested(program, name):
    """``name`` and the names of the structures inside it."""
    found, pending = set(), [name]
    while pending:
        name = pending.pop()
        if name in found or name not in program.structs:
            continue
        found.add(name)
        pending += [
            _name(member.member_type)
            for member in getattr(program.structs[name], "members", None) or []
        ]
    return found


def _struct_lists(ast):
    yield ast.structs
    for stage in ast.stages.values():
        if getattr(stage, "local_structs", None):
            yield stage.local_structs


def _variable_lists(ast):
    yield ast.global_variables or []
    for stage in ast.stages.values():
        yield getattr(stage, "local_variables", None) or []
