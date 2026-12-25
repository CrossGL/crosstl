"""Explicit storage-buffer bindings of SPIR-V entry-point parameters.

An entry point that declares its resources as parameters, as Metal kernels do, can mix explicit and allocated
bindings: a ``device float *out [[buffer(0)]]`` parameter keeps binding 0, while a ``texture2d<float> source
[[texture(0)]]`` parameter has no Vulkan binding of its own and takes the next free one. MSL numbers buffers,
textures and samplers in separate index spaces (MSL 5.2.1), so both parameters can say 0. Parameters are processed
in order, so the texture used to take binding 0 before the buffer claimed it, and the buffer was then refused as a
duplicate. :func:`reserve_entry_buffer_bindings` reserves every explicit storage-buffer binding of an entry point's
parameters before any of them is allocated, so the allocated ones go around them. Two parameters that claim the same
binding are still refused when the second one is declared.

A parameter indexed by ``@ buffer(n)`` is placed by :func:`.spirv_argument_tables.plan_entry_descriptor_slots`
instead, with the entry point's texture and sampler tables, so only exact ``@ binding`` storage buffers are reserved
here.
"""

from __future__ import annotations

from .spirv_argument_tables import argument_table_index

__all__ = [
    "entry_buffer_table_bindings",
    "reserve_entry_buffer_bindings",
    "restore_shadowed_globals",
    "shadowed_global_state",
]


def shadowed_global_state(codegen, function_node):
    """What the generator knows of the module's variables whose names parameters of an entry point take.

    A resource parameter is declared as a module variable of its own and takes over the name in every table, so the
    entry points after it, which use the global, need the entries back (:func:`restore_shadowed_globals`).
    """
    names = {
        name
        for name in (
            getattr(parameter, "name", None)
            for parameter in codegen.function_parameters(function_node)
        )
        if name in codegen.global_variables
    }
    if not names:
        return None
    tables = {
        field: {name: table[name] for name in names if name in table}
        for field, table in vars(codegen).items()
        if isinstance(table, dict)
    }
    return names, tables


def restore_shadowed_globals(codegen, state) -> None:
    """Give the names of :func:`shadowed_global_state` back to the module's variables."""
    if state is None:
        return
    names, tables = state
    for field, entries in tables.items():
        table = getattr(codegen, field)
        for name in names:
            if isinstance(table.get(name), int):
                # A count of the uses of a name goes on.
                continue
            if name in entries:
                table[name] = entries[name]
            else:
                table.pop(name, None)


def entry_buffer_table_bindings(codegen, ast) -> frozenset:
    """The ``(set, n)`` of every entry point parameter ``@ buffer(n)`` of the program.

    Module resources are declared before any entry point. One without a binding, such as the textures of a Metal
    argument buffer, goes around these, so that the buffers keep the numbers the host binds them to.
    """
    bindings = set()
    for stage in (getattr(ast, "stages", None) or {}).values():
        entry = getattr(stage, "entry_point", None)
        for parameter in getattr(entry, "parameters", None) or []:
            index = argument_table_index(codegen, parameter, ("buffer",))
            if index is not None:
                bindings.add((codegen.resource_descriptor_set(parameter), index[1]))
    return frozenset(bindings)


def reserve_entry_buffer_bindings(codegen, parameters) -> int:
    """Reserve the explicit ``(set, binding)`` of each storage-buffer parameter; returns how many were reserved."""
    reserved = 0
    for parameter in parameters:
        declared = getattr(parameter, "param_type", getattr(parameter, "vtype", None))
        if declared is None:
            continue
        type_name = codegen.type_name_from_value(declared)
        if not codegen.is_structured_buffer_declared_type_name(type_name):
            continue
        if argument_table_index(codegen, parameter) is not None:
            continue
        binding = codegen.explicit_descriptor_binding(parameter)
        if binding is None:
            continue
        key = (codegen.resource_descriptor_set(parameter), binding)
        if key not in codegen.used_resource_bindings:
            codegen.reserved_resource_bindings.add(key)
            reserved += 1
    return reserved
