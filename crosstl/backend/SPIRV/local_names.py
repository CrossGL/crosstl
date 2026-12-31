"""Distinct names for a SPIR-V function's parameters and local variables.

``OpName`` is debug information: SPIR-V lets any number of ids carry the same name (SPIR-V 1.6 section 3.32.2), and
glslang names every temporary it creates for an ``in`` argument ``param``. The importer declares each
``Function``-storage ``OpVariable`` as a CrossGL local by its name, so two locals called ``param`` became one
redeclared variable, which every target compiler rejects. :func:`function_local_names` gives the function its own
name table in which each parameter, local and named value keeps its name the first time it appears and later ones take the first
``name_N`` no id in the module is named.

C-family scoping lets a local hide a function of the same name for the rest of its scope, so GLSL, HLSL and MSL
reject ``float twice; ... twice(x)``. glslang names a local after its source variable, which may share a name with a
function of the module, so a parameter or local named like one of the module's functions (``reserved``) also takes the
first free ``name_N``.

SPIR-V reads a member of a uniform block through the block's variable, and CrossGL by the member's name alone, as GLSL
does for a block without an instance name. ``float metallic; metallic = material.metallic;`` therefore became
``metallic = metallic``, a read of the uninitialized local in every target. :func:`module_scope_names` gives the names
of the module's variables and of the members of its blocks, which a local may not take either.

Two variables of the module may share a name as well: the kernels of one Metal file each have a buffer ``o``, and slangc
makes a payload variable for each place that traces, all named after the source's one payload. CrossGL declares them
at module scope, so :func:`separate_variable_names` keeps the name of the first one.
"""

from __future__ import annotations

from .ray_tracing_import import RAY_STORAGE

__all__ = ["function_local_names", "module_scope_names", "separate_variable_names"]

_BLOCK_STORAGE = frozenset({"PushConstant", "StorageBuffer", "Uniform"})
_RESOURCE_STORAGE = _BLOCK_STORAGE | {"UniformConstant"}
_WITHOUT_LOCAL = frozenset({"OpFunction", "OpLabel"})
# The operand that names the type a pointer or array type is made of.
_ELEMENT_OPERAND = {
    "OpTypePointer": 1,
    "OpTypeArray": 0,
    "OpTypeRuntimeArray": 0,
}


def separate_variable_names(variables, names):
    """Give every resource and ray variable of the module a name of its own in ``names``."""
    used, seen = set(names.values()), set()
    for variable in variables:
        name = names.get(variable["id"])
        storage = variable.get("storage_class")
        if not name or not (storage in _RESOURCE_STORAGE or storage in RAY_STORAGE):
            continue
        if name in seen:
            suffix = 1
            while f"{name}_{suffix}" in used:
                suffix += 1
            name = names[variable["id"]] = f"{name}_{suffix}"
            used.add(name)
        seen.add(name)


def module_scope_names(instructions, names, member_names):
    """The names that the module's variables, and the members of its blocks, have outside its functions."""
    elements, found = {}, set()
    for result_id, opcode, operands, _line in instructions:
        if opcode == "OpFunction":
            break
        if opcode in _ELEMENT_OPERAND and len(operands) > _ELEMENT_OPERAND[opcode]:
            elements[result_id] = operands[_ELEMENT_OPERAND[opcode]]
        elif opcode == "OpVariable" and len(operands) >= 2:
            found.add(names.get(result_id))
            if operands[1] in _BLOCK_STORAGE:
                type_id = operands[0]
                while type_id in elements:
                    type_id = elements[type_id]
                found.update(member_names.get(type_id, {}).values())
    return frozenset(name for name in found if name)


def _local_ids(raw_instructions):
    for result_id, opcode, operands, _line in raw_instructions:
        if not result_id:
            continue
        if opcode == "OpFunctionParameter":
            yield result_id
        elif (
            opcode == "OpVariable" and len(operands) >= 2 and operands[1] == "Function"
        ):
            yield result_id
    # Compilers other than glslang also name the values of a function, such as Slang's ``x`` for what a variable ``x``
    # starts with. A value that is held in a local is declared by that name.
    for result_id, opcode, _operands, _line in raw_instructions:
        if result_id and opcode not in _WITHOUT_LOCAL:
            yield result_id


def function_local_names(raw_instructions, names, reserved=frozenset()):
    """``names``, or a copy of it in which the function's locals and parameters have distinct names.

    A local or parameter is also renamed when its name is in ``reserved``, the names that the module declares.
    """
    local_ids = list(dict.fromkeys(_local_ids(raw_instructions)))
    seen = {}
    for value_id in local_ids:
        name = names.get(value_id)
        if name:
            seen[name] = seen.get(name, 0) + 1
    if all(count == 1 and name not in reserved for name, count in seen.items()):
        return names

    local = dict(names)
    used = {name for name in names.values() if name} | set(reserved)
    kept = set()
    for value_id in local_ids:
        name = names.get(value_id)
        if not name:
            continue
        if name not in kept and name not in reserved:
            kept.add(name)
            continue
        suffix = 1
        while f"{name}_{suffix}" in used:
            suffix += 1
        unique = f"{name}_{suffix}"
        used.add(unique)
        local[value_id] = unique
    return local
